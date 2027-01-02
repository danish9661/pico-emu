/*
 * RV32 v2 loop-level WASM trace compiler (Emscripten builds only).
 *
 * Compiles hot RV32/RV32C loops (body ending in a backward branch or jump
 * to start_pc) into a single WebAssembly function that:
 *   - Hoists all referenced guest registers into WASM i32 locals (x86-64
 *     hardware registers under V8 TurboFan).
 *   - Stays inside a native WASM `loop` across iterations up to `budget`
 *     with zero cross-module call_indirect overhead per branch.
 *   - Side-exits cleanly (flushing dirty locals + pc + exact retired
 *     count) on any exit branch, non-SRAM/unaligned access, or budget.
 */

#ifdef __EMSCRIPTEN__

#include <stdint.h>
#include <stddef.h>
#include <emscripten.h>
#include "rp2350_rv/rv_cpu.h"
#include "rp2350_rv/rv_icache.h"
#include "rp2350_rv/rv_membus.h"
#include "rp2350_rv/rv_bootrom.h"
#include "rp2350_rv/rp2350_memmap.h"

#define RV_JIT_CACHE_SIZE  4096
#define RV_JIT_CACHE_MASK  (RV_JIT_CACHE_SIZE - 1)
#define RV_JIT_THRESHOLD   8
#define RV_JIT_MAX_INSNS   48
#define RV_JIT_MAX_MODULES 1024

/* Compiled loop signature: (x_ptr, pc_ptr, sram_ptr, budget) -> retired insns */
typedef int (*rv_jit_loop_fn_t)(uint32_t *x, uint32_t *pc, uint8_t *sram, int budget);

typedef struct {
    uint32_t         tag;
    uint32_t         hits;
    rv_jit_loop_fn_t fn;
    uint8_t          dead;
} rv_jit_slot_t;

static rv_jit_slot_t rv_jit_cache[RV_JIT_CACHE_SIZE];
static int rv_jit_compiled_count = 0;

typedef struct {
    uint32_t pc;
    int32_t  imm;
    uint8_t  cls;
    uint8_t  rd;
    uint8_t  rs1;
    uint8_t  rs2;
    uint8_t  f3;
    uint8_t  sz;
    uint8_t  pad[2];
} rv_jit_insn_t;

void rv_wasm_jit_reset(void) {
    for (int i = 0; i < RV_JIT_CACHE_SIZE; i++) {
        rv_jit_cache[i].tag = 0xFFFFFFFFu;
        rv_jit_cache[i].hits = 0;
        rv_jit_cache[i].fn = NULL;
        rv_jit_cache[i].dead = 0;
    }
    rv_jit_compiled_count = 0;
}

EM_JS(int, rv_wasm_jit_compile_loop_js, (const void *insns_ptr, int count, uint32_t sram_base, uint32_t sram_limit), {
    try {
        var mem = (typeof wasmMemory !== 'undefined') ? wasmMemory : Module['wasmMemory'];
        var tbl = (typeof wasmTable !== 'undefined') ? wasmTable : Module['wasmTable'];
        if (!mem || !tbl || count < 2) return 0;

        var u8 = HEAPU8, u32 = HEAPU32, i32 = HEAP32;
        var insns = [];
        for (var i = 0; i < count; i++) {
            var base = (insns_ptr >> 2) + i * 4;
            var b8 = insns_ptr + i * 16;
            insns.push({
                pc:  u32[base] >>> 0,
                imm: i32[base + 1] | 0,
                cls: u8[b8 + 8],
                rd:  u8[b8 + 9],
                rs1: u8[b8 + 10],
                rs2: u8[b8 + 11],
                f3:  u8[b8 + 12],
                sz:  u8[b8 + 13],
            });
        }
        var start_pc = insns[0].pc >>> 0;

        // Enum values must match include/rp2350_rv/rv_icache.h
        var C_ADDI = 1, C_LI = 2, C_LUI = 3, C_ADDI16SP = 4;
        var C_SRLI = 5, C_SRAI = 6, C_ANDI = 7;
        var C_SUB = 8, C_XOR = 9, C_OR = 10, C_AND = 11;
        var C_LW = 12, C_SW = 13, C_LWSP = 14, C_SWSP = 15;
        var C_ADDI4SPN = 16;
        var C_SLLI = 22, C_MV = 23, C_ADD = 24;
        var C_BEQZ = 27, C_BNEZ = 28, C_J = 29;
        var OP_LUI = 31, OP_AUIPC = 32;
        var OP_BRANCH = 35, OP_LOAD = 36, OP_STORE = 37;
        var OP_IMM = 38, OP_REG = 39, OP_REGX = 40;
        var FENCE = 43;

        // Verify the last instruction closes the loop back to start_pc
        var last = insns[count - 1];
        var back_target = (last.pc + last.imm) >>> 0;
        var is_back_branch =
            (last.cls === OP_BRANCH || last.cls === C_BEQZ || last.cls === C_BNEZ || last.cls === C_J) &&
            back_target === start_pc;
        if (!is_back_branch) return 0;

        // Track referenced and written guest registers so we hoist them to WASM locals
        var regRead = new Uint8Array(32);
        var regWrite = new Uint8Array(32);
        function markR(r) { if (r > 0 && r < 32) regRead[r] = 1; }
        function markW(r) { if (r > 0 && r < 32) regWrite[r] = 1; }

        for (var i = 0; i < count; i++) {
            var e = insns[i];
            switch (e.cls) {
            case OP_LUI: case C_LUI: case C_LI: case OP_AUIPC:
                markW(e.rd); break;
            case C_ADDI: case C_SLLI: case C_SRLI: case C_SRAI: case C_ANDI:
                markR(e.rd); markW(e.rd); break;
            case C_ADDI16SP:
                markR(2); markW(2); break;
            case C_ADDI4SPN:
                markR(2); markW(e.rd); break;
            case C_MV:
                markR(e.rs2); markW(e.rd); break;
            case C_ADD: case C_SUB: case C_XOR: case C_OR: case C_AND:
                markR(e.rd); markR(e.rs2); markW(e.rd); break;
            case OP_IMM:
                markR(e.rs1); markW(e.rd); break;
            case OP_REG:
                markR(e.rs1); markR(e.rs2); markW(e.rd); break;
            case OP_REGX:
                if (e.imm === 0x01 && e.f3 === 0) { markR(e.rs1); markR(e.rs2); markW(e.rd); }
                else if (e.imm === 0x10 && (e.f3 === 2 || e.f3 === 4 || e.f3 === 6)) { markR(e.rs1); markR(e.rs2); markW(e.rd); }
                else return 0;
                break;
            case C_LW:
                markR(e.rs1); markW(e.rd); break;
            case C_LWSP:
                markR(2); markW(e.rd); break;
            case C_SW:
                markR(e.rs1); markR(e.rs2); break;
            case C_SWSP:
                markR(2); markR(e.rs2); break;
            case OP_LOAD:
                if (e.f3 !== 2) return 0;
                markR(e.rs1); markW(e.rd); break;
            case OP_STORE:
                if (e.f3 !== 2) return 0;
                markR(e.rs1); markR(e.rs2); break;
            case OP_BRANCH:
                if (e.f3 !== 0 && e.f3 !== 1 && e.f3 !== 4 && e.f3 !== 5 && e.f3 !== 6 && e.f3 !== 7) return 0;
                markR(e.rs1); markR(e.rs2); break;
            case C_BEQZ: case C_BNEZ:
                markR(e.rs1); break;
            case C_J: case FENCE:
                break;
            default:
                return 0;
            }
        }

        // Assign WASM locals:
        //   0=x_ptr, 1=pc_ptr, 2=sram_ptr, 3=budget
        //   4=L_N (total retired), 5=L_ADDR, 6=L_OFF
        //   7.. = hoisted guest registers
        var L_N = 4, L_ADDR = 5, L_OFF = 6;
        var regLocal = new Int8Array(32);
        for (var r = 0; r < 32; r++) regLocal[r] = -1;
        var nextLocal = 7;
        var liveRegs = [];
        var dirtyRegs = [];
        for (var r = 1; r < 32; r++) {
            if (regRead[r] || regWrite[r]) {
                regLocal[r] = nextLocal++;
                liveRegs.push(r);
                if (regWrite[r]) dirtyRegs.push(r);
            }
        }
        var extraLocals = nextLocal - 4; // L_N, L_ADDR, L_OFF + liveRegs

        var code = [];
        function uleb(v) {
            v = v >>> 0;
            do { var b = v & 0x7f; v >>>= 7; if (v) b |= 0x80; code.push(b); } while (v);
        }
        function sleb(v) {
            v = v | 0;
            var more = true;
            while (more) {
                var b = v & 0x7f; v >>= 7;
                if ((v === 0 && !(b & 0x40)) || (v === -1 && (b & 0x40))) more = false;
                else b |= 0x80;
                code.push(b);
            }
        }
        function i32c(v) { code.push(0x41); sleb(v); }
        function lget(idx) { code.push(0x20); uleb(idx); }
        function lset(idx) { code.push(0x21); uleb(idx); }
        function get_r(r) {
            if (r === 0) { i32c(0); return; }
            lget(regLocal[r]);
        }
        function set_r_end(r) {
            if (r === 0) { code.push(0x1a); return; } // drop
            lset(regLocal[r]);
        }
        function emit_flush_and_return(exit_pc, extra_n) {
            for (var k = 0; k < dirtyRegs.length; k++) {
                var rr = dirtyRegs[k];
                lget(0); lget(regLocal[rr]);
                code.push(0x36, 0x02); uleb(rr * 4);
            }
            lget(1); i32c(exit_pc | 0); code.push(0x36, 0x02, 0x00);
            lget(L_N);
            if (extra_n) { i32c(extra_n | 0); code.push(0x6a); }
            code.push(0x0f); // return
        }
        function emit_sram_lw(pc, rd, base_reg, imm, n_done) {
            get_r(base_reg);
            if (imm) { i32c(imm); code.push(0x6a); }
            lset(L_ADDR);
            lget(L_ADDR); i32c(3); code.push(0x71);
            lget(L_ADDR); i32c(sram_base | 0); code.push(0x6b);
            lset(L_OFF);
            lget(L_OFF); i32c(sram_limit | 0); code.push(0x4b); // i32.gt_u
            code.push(0x72); // i32.or
            code.push(0x04, 0x40);
            emit_flush_and_return(pc, n_done);
            code.push(0x0b);
            if (rd !== 0) {
                lget(2); lget(L_OFF); code.push(0x6a);
                code.push(0x28, 0x02, 0x00);
                set_r_end(rd);
            }
        }
        function emit_sram_sw(pc, rs2, base_reg, imm, n_done) {
            get_r(base_reg);
            if (imm) { i32c(imm); code.push(0x6a); }
            lset(L_ADDR);
            lget(L_ADDR); i32c(3); code.push(0x71);
            lget(L_ADDR); i32c(sram_base | 0); code.push(0x6b);
            lset(L_OFF);
            lget(L_OFF); i32c(sram_limit | 0); code.push(0x4b); // i32.gt_u
            code.push(0x72);
            code.push(0x04, 0x40);
            emit_flush_and_return(pc, n_done);
            code.push(0x0b);
            lget(2); lget(L_OFF); code.push(0x6a);
            get_r(rs2);
            code.push(0x36, 0x02, 0x00);
        }

        // Prologue: load live registers from x_ptr once
        for (var k = 0; k < liveRegs.length; k++) {
            var rr = liveRegs[k];
            if (regRead[rr]) {
                lget(0); code.push(0x28, 0x02); uleb(rr * 4);
                lset(regLocal[rr]);
            }
        }
        i32c(0); lset(L_N);

        // loop $L (void)
        code.push(0x03, 0x40);

        for (var i = 0; i < count - 1; i++) {
            var e = insns[i];
            var rd = e.rd, rs1 = e.rs1, rs2 = e.rs2, imm = e.imm, f3 = e.f3, pc = e.pc;
            switch (e.cls) {
            case OP_LUI: case C_LUI: case C_LI:
                if (rd) { i32c(imm); set_r_end(rd); } break;
            case OP_AUIPC:
                if (rd) { i32c((pc + imm) | 0); set_r_end(rd); } break;
            case C_ADDI:
                if (rd) { get_r(rd); i32c(imm); code.push(0x6a); set_r_end(rd); } break;
            case C_ADDI16SP:
                get_r(2); i32c(imm); code.push(0x6a); set_r_end(2); break;
            case C_ADDI4SPN:
                if (rd) { get_r(2); i32c(imm); code.push(0x6a); set_r_end(rd); } break;
            case C_MV:
                if (rd) { get_r(rs2); set_r_end(rd); } break;
            case C_ADD:
                if (rd) { get_r(rd); get_r(rs2); code.push(0x6a); set_r_end(rd); } break;
            case C_SUB:
                if (rd) { get_r(rd); get_r(rs2); code.push(0x6b); set_r_end(rd); } break;
            case C_XOR:
                if (rd) { get_r(rd); get_r(rs2); code.push(0x73); set_r_end(rd); } break;
            case C_OR:
                if (rd) { get_r(rd); get_r(rs2); code.push(0x72); set_r_end(rd); } break;
            case C_AND:
                if (rd) { get_r(rd); get_r(rs2); code.push(0x71); set_r_end(rd); } break;
            case C_SLLI:
                if (rd) { get_r(rd); i32c(imm & 31); code.push(0x74); set_r_end(rd); } break;
            case C_SRLI:
                if (rd) { get_r(rd); i32c(imm & 31); code.push(0x76); set_r_end(rd); } break;
            case C_SRAI:
                if (rd) { get_r(rd); i32c(imm & 31); code.push(0x75); set_r_end(rd); } break;
            case C_ANDI:
                if (rd) { get_r(rd); i32c(imm); code.push(0x71); set_r_end(rd); } break;
            case OP_IMM:
                if (rd) {
                    get_r(rs1);
                    if (f3 === 0) { i32c(imm); code.push(0x6a); }
                    else if (f3 === 1) { i32c(imm & 31); code.push(0x74); }
                    else if (f3 === 2) { i32c(imm); code.push(0x48); }
                    else if (f3 === 3) { i32c(imm); code.push(0x49); }
                    else if (f3 === 4) { i32c(imm); code.push(0x73); }
                    else if (f3 === 5) { i32c(imm & 31); code.push((imm & 0x400) ? 0x75 : 0x76); }
                    else if (f3 === 6) { i32c(imm); code.push(0x72); }
                    else { i32c(imm); code.push(0x71); }
                    set_r_end(rd);
                }
                break;
            case OP_REG:
                if (rd) {
                    get_r(rs1); get_r(rs2);
                    var sub = (imm === 0x20);
                    if (f3 === 0) code.push(sub ? 0x6b : 0x6a);
                    else if (f3 === 1) code.push(0x74);
                    else if (f3 === 2) code.push(0x48);
                    else if (f3 === 3) code.push(0x49);
                    else if (f3 === 4) code.push(0x73);
                    else if (f3 === 5) code.push(sub ? 0x75 : 0x76);
                    else if (f3 === 6) { if (sub) { i32c(-1); code.push(0x73); } code.push(0x72); }
                    else { if (sub) { i32c(-1); code.push(0x73); } code.push(0x71); }
                    set_r_end(rd);
                }
                break;
            case OP_REGX:
                if (rd) {
                    if (imm === 0x01 && f3 === 0) { get_r(rs1); get_r(rs2); code.push(0x6c); }
                    else if (imm === 0x10 && f3 === 2) { get_r(rs2); get_r(rs1); i32c(1); code.push(0x74, 0x6a); }
                    else if (imm === 0x10 && f3 === 4) { get_r(rs2); get_r(rs1); i32c(2); code.push(0x74, 0x6a); }
                    else if (imm === 0x10 && f3 === 6) { get_r(rs2); get_r(rs1); i32c(3); code.push(0x74, 0x6a); }
                    else return 0;
                    set_r_end(rd);
                }
                break;
            case C_LW: emit_sram_lw(pc, rd, rs1, imm, i); break;
            case C_LWSP: emit_sram_lw(pc, rd, 2, imm, i); break;
            case C_SW: emit_sram_sw(pc, rs2, rs1, imm, i); break;
            case C_SWSP: emit_sram_sw(pc, rs2, 2, imm, i); break;
            case OP_LOAD: emit_sram_lw(pc, rd, rs1, imm, i); break;
            case OP_STORE: emit_sram_sw(pc, rs2, rs1, imm, i); break;
            case FENCE: break;
            case C_BEQZ: case C_BNEZ:
                get_r(rs1); code.push(0x45);
                if (e.cls === C_BNEZ) code.push(0x45);
                code.push(0x04, 0x40);
                emit_flush_and_return((pc + imm) >>> 0, i + 1);
                code.push(0x0b);
                break;
            case OP_BRANCH:
                get_r(rs1); get_r(rs2);
                if (f3 === 0) code.push(0x46);
                else if (f3 === 1) code.push(0x47);
                else if (f3 === 4) code.push(0x48);
                else if (f3 === 5) code.push(0x4e);
                else if (f3 === 6) code.push(0x49);
                else code.push(0x4f);
                code.push(0x04, 0x40);
                emit_flush_and_return((pc + imm) >>> 0, i + 1);
                code.push(0x0b);
                break;
            default:
                return 0;
            }
        }

        // Closing back-edge instruction
        lget(L_N); i32c(count); code.push(0x6a); lset(L_N);
        var exit_fallthrough = (last.pc + last.sz) >>> 0;
        if (last.cls === C_J) {
            // Unconditional back-edge: continue while L_N + count <= budget
            lget(L_N); i32c(count); code.push(0x6a);
            lget(3); code.push(0x4c); // i32.le_s
            code.push(0x0d, 0x00); // br_if $L
            emit_flush_and_return(start_pc, 0);
        } else {
            // Conditional back-edge
            if (last.cls === C_BEQZ || last.cls === C_BNEZ) {
                get_r(last.rs1); code.push(0x45);
                if (last.cls === C_BNEZ) code.push(0x45);
            } else {
                get_r(last.rs1); get_r(last.rs2);
                if (last.f3 === 0) code.push(0x46);
                else if (last.f3 === 1) code.push(0x47);
                else if (last.f3 === 4) code.push(0x48);
                else if (last.f3 === 5) code.push(0x4e);
                else if (last.f3 === 6) code.push(0x49);
                else code.push(0x4f);
            }
            code.push(0x04, 0x40); // if (taken -> back to start_pc)
            lget(L_N); i32c(count); code.push(0x6a);
            lget(3); code.push(0x4c); // i32.le_s
            code.push(0x0d, 0x00); // br_if $L
            emit_flush_and_return(start_pc, 0);
            code.push(0x0b); // end if
            emit_flush_and_return(exit_fallthrough, 0);
        }
        code.push(0x0b); // end loop

        // Fallback return (unreachable)
        i32c(0);

        // Assemble WASM binary
        var out = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
        function pushUleb(arr, v) {
            v = v >>> 0;
            do { var b = v & 0x7f; v >>>= 7; if (v) b |= 0x80; arr.push(b); } while (v);
        }
        function section(id, body) {
            out.push(id);
            pushUleb(out, body.length);
            for (var k = 0; k < body.length; k++) out.push(body[k]);
        }
        // Type section: (i32, i32, i32, i32) -> i32
        section(1, [1, 0x60, 4, 0x7f, 0x7f, 0x7f, 0x7f, 1, 0x7f]);
        var pages = (mem.buffer.byteLength >>> 16) >>> 0;
        var imp = [1, 3, 101, 110, 118, 1, 109, 0x02, 0x01];
        pushUleb(imp, pages); pushUleb(imp, 4096);
        section(2, imp);
        section(3, [1, 0]);
        section(7, [1, 1, 102, 0x00, 0]);
        var fnBody = [1];
        pushUleb(fnBody, extraLocals);
        fnBody.push(0x7f);
        for (var k = 0; k < code.length; k++) fnBody.push(code[k]);
        fnBody.push(0x0b);
        var codeSec = [1];
        pushUleb(codeSec, fnBody.length);
        for (var k = 0; k < fnBody.length; k++) codeSec.push(fnBody[k]);
        section(10, codeSec);

        var mod = new WebAssembly.Module(new Uint8Array(out));
        var inst = new WebAssembly.Instance(mod, { env: { m: mem } });
        var idx = tbl.length;
        tbl.grow(1);
        tbl.set(idx, inst.exports.f);
        return idx;
    } catch (err) {
        return 0;
    }
});

int rv_wasm_jit_run(rv_cpu_state_t *cpu, int budget) {
    if (!cpu->icache || !cpu->bus || budget < 4) return 0;
    uint32_t pc = cpu->pc;
    if (pc < RV_ROM_FN_LAST) return 0;
    rv_jit_slot_t *slot = &rv_jit_cache[(pc >> 1) & RV_JIT_CACHE_MASK];
    if (slot->tag == pc) {
        if (slot->fn) {
            rv_membus_state_t *bus = (rv_membus_state_t *)cpu->bus;
            int n = slot->fn(cpu->x, &cpu->pc, bus->sram, budget);
            if (n > 0) {
                cpu->x[0] = 0;
                cpu->step_count += (uint32_t)n;
                cpu->cycle_count += (uint32_t)n;
                cpu->instret_count += (uint32_t)n;
                return n;
            }
            return 0;
        }
        if (slot->dead) return 0;
        if (++slot->hits < RV_JIT_THRESHOLD) return 0;
        if (rv_jit_compiled_count >= RV_JIT_MAX_MODULES) { slot->dead = 1; return 0; }

        rv_icache_t *ic = (rv_icache_t *)cpu->icache;
        rv_jit_insn_t seq[RV_JIT_MAX_INSNS];
        int cnt = 0;
        uint32_t cur = pc;
        int found_loop = 0;
        while (cnt < RV_JIT_MAX_INSNS) {
            const rv_icache_entry_t *e = &ic->entries[(cur >> 1) & RV_ICACHE_MASK];
            if (e->tag != cur || e->cls == RVCLS_NONE || e->cls == RVCLS_SYSTEM) break;
            seq[cnt].pc  = cur;
            seq[cnt].imm = e->imm;
            seq[cnt].cls = e->cls;
            seq[cnt].rd  = e->rd;
            seq[cnt].rs1 = e->rs1;
            seq[cnt].rs2 = e->rs2;
            seq[cnt].f3  = e->f3;
            seq[cnt].sz  = e->size;
            cnt++;
            if ((e->cls == RVCLS_OP_BRANCH || e->cls == RVCLS_C_BEQZ ||
                 e->cls == RVCLS_C_BNEZ || e->cls == RVCLS_C_J) &&
                (uint32_t)(cur + (uint32_t)e->imm) == pc) {
                found_loop = 1;
                break;
            }
            if (e->cls == RVCLS_C_J || e->cls == RVCLS_C_JAL || e->cls == RVCLS_C_JR ||
                e->cls == RVCLS_C_JALR || e->cls == RVCLS_OP_JAL || e->cls == RVCLS_OP_JALR)
                break;
            cur += e->size;
        }
        if (!found_loop || cnt < 2) { slot->dead = 1; return 0; }
        int idx = rv_wasm_jit_compile_loop_js(seq, cnt, RP2350_SRAM_BASE, RV_SRAM_SIZE - 4u);
        if (idx > 0) {
            slot->fn = (rv_jit_loop_fn_t)(uintptr_t)idx;
            rv_jit_compiled_count++;
            rv_membus_state_t *bus = (rv_membus_state_t *)cpu->bus;
            int n = slot->fn(cpu->x, &cpu->pc, bus->sram, budget);
            if (n > 0) {
                cpu->x[0] = 0;
                cpu->step_count += (uint32_t)n;
                cpu->cycle_count += (uint32_t)n;
                cpu->instret_count += (uint32_t)n;
                return n;
            }
        } else {
            slot->dead = 1;
        }
        return 0;
    }
    slot->tag = pc;
    slot->hits = 1;
    slot->fn = NULL;
    slot->dead = 0;
    return 0;
}

#endif /* __EMSCRIPTEN__ */
