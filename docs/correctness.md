# Correctness and result semantics

This document defines what the six tools establish, what they do not
establish, and the minimum evidence expected before a build is used for a long
search.

## PRP is not a primality proof

GFPS, GPRPS, and GFPPS perform probable-prime checks. Passing such a check means that a
candidate satisfies the implemented congruence for the selected witness. It
does not constitute a deterministic proof that the candidate is prime.

- A failed PRP check identifies a composite, assuming the arithmetic execution
  was correct.
- A passed PRP check is a PRP hit and must be independently rechecked.
- Publication as a prime requires a deterministic proof or certificate from an
  appropriate independent program.

Do not label a checker `PRP` result as `prime` merely because the final
residue is one.

## Checker arithmetic

### GFPS

GFPS represents residues modulo `b^(2^n)+1` and uses CUDA NTT convolution,
centered CRT reconstruction, and balanced carry normalization. Depending on the
coefficient bound, the resident path selects three or four NTT primes. It must
abort rather than continue when the centered CRT range is insufficient.

GFPS 4.4 batches carry work only with a persistent convergence-failure flag.
Every accepted batch has either passed those checks or been restored and
replayed from its saved start using adaptive carry. Validate both paths,
including forced replay, before changing batching or carry bounds.
The fused carry path in 4.4 uses distinct read/write arrays for adjacent carry
propagation and checks the same fixed point as the old carry rotation. Its
failure latch is never cleared by later steps in the same batch. Non-batched,
reference-mode, and reduced-duty execution retain adaptive normalization.

For even `b`, the ordinary balanced alphabet has exactly one missing residue
class. GFPS includes the additional canonical representation

```text
d[0] = -b/2
d[i] = 1-b/2, i > 0
```

for that class. Checkpoints authenticate their metadata and digits and validate
the ordinary or special digit range before resuming.

### GPRPS

GPRPS checks `N = k*b^n+c`, where `c` is `+1` or `-1`. Its accepted production
path uses integer NTT/CRT arithmetic and exact carry/reduction logic. Runtime
tuning parameters such as NTT block count and window size change scheduling and
performance, not the intended modular result.

`--verify-cpp-int` requests an independent Boost.Multiprecision repetition for
supported checks. It is useful for validation, but its use does not turn a
Fermat PRP result into a deterministic primality proof.

### PRPS

PRPS is the base-2 specialisation of GPRPS: `N = k*2^n+c` with `c` equal to
`+1` or `-1`. The exponentiation chain is simplified to `x0 = a^k` followed by
exactly `n` squarings, which makes a Fermat residue plus a full proof
certificate cheap enough to produce on every check.

The optional certificate is written through `PRPS_POINTS` / `PRPS_COUNT`
plus `PRPS_CERT`. The resulting file is byte-identical to what `prst` produces
for the same expression, witness and proof-point count, and `prst -proof cert`
accepts it. Verifying a certificate costs a few seconds of CPU at n = 3.5M,
because it expands the recorded points into X and performs M squarings rather
than repeating the chain.

`--checkpoint FILE` stores the processed square count and the current residue.
A companion `FILE.points` records how much of the proof-point dump is already
on disk, so a resumed run appends the remaining points. A resumed run yields a
bit-identical residue and a byte-identical certificate. An interruption costs
at most `--checkpoint-every-bits` of work; without `--checkpoint`, interrupted
progress cannot be recovered.

As with GPRPS, a Fermat PRP result is not a deterministic primality proof, and
neither checkpoint integrity nor the certificate substitution makes it one.
The certificate proves the arithmetic chain, not the primality claim.

`PRPS_PROOFNOTES=<directory>` additionally writes the eleven proof-note files
that `prst -proof save 512` writes, in the same binary format. These are the
input to `prst -proof build`, the step a third-party checker has to run itself
because it is what ties the proof to the number being tested; a finished
certificate cannot substitute for them. The notes are produced from the same
product tree the certificate is built from, so the GPU work is unchanged.
Only the Fermat family is covered. For `k*2^n-1`, an even `n` with `k ≡ 1
(mod 3)` makes the candidate divisible by 3, so the base-3 witness is not
invertible modulo N and the run stops after writing the certificate.

### GFPPS

GFPPS checks `k*n!+/-1` and `k*n#+/-1`, with `n#` defined as the product of
primes up to n. It uses general Montgomery reduction with two-prime integer
NTT convolution and fused small-witness scaling. The implementation checks
CRT capacity, REDC low-part cancellation, and carry/high-part bounds. Accepted
Montgomery states are canonical; one final decode is required before comparing
the Fermat residue with 1.

The SHA-256-protected `GFPPS001` checkpoint is portable between Linux and
Windows. It saves the expression, witness, progress, modulus digest, and
canonical limbs. Saving is opt-in through `--checkpoint FILE`; absent that
option, interrupted progress cannot be recovered. `PARTIAL` and `INTERRUPTED`
are never completed PRP classifications. `--verify-cpp-int` explicitly repeats
small prefixes (modulus at most 8192 bits) and does not provide a prime proof.
Neither checkpoint integrity nor range checks provide Gerbicz-style arithmetic
error detection; independently recheck meaningful hits.

## Siever semantics

GFNSV, GPRSV_K, GPRSV_N, and GNCWSV remove candidates for which they find a factor in the
requested prime interval. A surviving term has only survived that sieve range.

- A reported factor should exactly divide the displayed candidate.
- Use `--verify` for GPRSV_K/GPRSV_N/GNCWSV when validating a build or changing kernels;
  GFNSV verifies factors on the CPU by default unless `--no-verify` is supplied.
- Compare uninterrupted and resumed runs over small ranges.
- Preserve the input, output header, prime bounds, factors file, and command
  line needed to reproduce a sieve run.

An empty factor file is not proof that all candidates are prime, and a survivor
file is not a PRP result.

## Required validation matrix

Every release candidate should pass the following checks before publication.

### Source-level checks

1. Compile all advertised `(tool, sm)` targets from the tagged source.
2. Confirm each artifact contains the advertised native target with
   `cuobjdump --list-elf`.
3. Record compiler warnings and reject builds with unresolved errors.
4. Confirm that no checkpoint, candidate, result, token, private URL, or local
   absolute path is included in the source archive.

### Checker tests

1. Run the built-in GFPS and GPRPS self-tests.
2. Compare small exact cases against an independent big-integer calculation.
3. Test both signs in GPRPS and both square/multiply branches used by each
   checker.
4. Compare known prefix checksums before and after every arithmetic
   optimization.
5. For GFPS, exercise three-prime and four-prime paths, both exponent-bit
   variants, the even-base special residue, checkpoint save/resume, corrupted
   checkpoint rejection, and insufficient-CRT rejection.
6. For GPRPS, exercise automatic and forced NTT blocks, automatic and forced
   windows, CUDA Graph enabled/disabled paths, and any persistent tuning cache.
7. Complete at least one end-to-end composite check with an unchanged expected
   final residue. Independently repeat any PRP hit.
8. For GFPPS, exercise both factorial/primorial families and signs, multiple
   witnesses, 64-bit k, pseudoprimes, Graph on/off, cross-system checkpoint
   resume, real interrupts, and damaged or mismatched checkpoint rejection.
   Use independent GMP/Boost calculations for the complete decoded residue.

### Siever tests

1. Compare small output ranges with direct divisibility enumeration.
2. Verify every emitted factor on the CPU.
3. Compare single-thread and multi-thread survivor sets.
4. Interrupt and resume a controlled run and compare it with an uninterrupted
   run.
5. Exercise built-in and optional primesieve prime-generation modes when both
   are available.
6. For GFNSV, compare paired-root and full-root survivor sets, keep a small
   prime candidate when a trial factor equals the candidate itself, and reject
   corrupted or mismatched resume state. Test interruption during root/batch
   work so no unprocessed prime interval is skipped.

When comparing two sieve builds, compare survivor files and the set of removed
expressions. If one expression has several factors in the requested interval,
parallel workers may record different valid first factors or a different factor
line order. This is acceptable only when every reported factor verifies and the
survivor and removed-expression sets are identical.

### Architecture status

Cross-compilation is not runtime validation. Release notes must distinguish:

- `built`: nvcc produced an artifact and its cubin target was inspected;
- `self-tested`: built-in GPU tests passed on that architecture;
- `end-to-end tested`: a recorded real check or sieve completed;
- `not runtime-tested`: no matching GPU was available.

Never copy runtime-test status from one SM target to another.

## Long-run safeguards

- Keep checkpoint and result files until the server or downstream workflow has
  confirmed receipt.
- Retain the exact executable hash and command line with every long result.
- Record GPU model, driver, CUDA build, architecture target, and source commit.
- Treat CUDA errors, failed postconditions, CRT-bound rejection, malformed
  checkpoints, and incomplete output as failed work rather than as a composite.
- Re-run important hits with an independent implementation and, when practical,
  different hardware.

Silent hardware faults and implementation defects cannot be excluded solely by
a successful process exit. Reproducible checksums and independent verification
are part of the result, not optional metadata.
