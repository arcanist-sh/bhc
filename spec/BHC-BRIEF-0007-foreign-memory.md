# BHC-BRIEF-0007: Foreign memory (`Ptr`, `Storable`, byte arrays)

**Status:** Accepted (2026-11-25); step 1 implemented 2026-11-25
**Motivation:** the compatibility index. After `colour`, `splitmix`,
`exceptions` and `unliftio-core`, the largest remaining blockers all stop on
raw memory:

| Package | Stops on | Blocks (index, 0.2.34) |
|---|---|---|
| `binary` | `Data.ByteString.Internal`/`unsafeUseAsCString`, `Storable` `peek` | 52 |
| `os-string` | `ShortByteString` internals, `ByteArray#` | 22 |
| `primitive` | `ByteArray#`/`MutableByteArray#` primops (`mutableByteArrayContents#`) | 15 |
| `data-default` | `ptrToIntPtr` (Foreign.Ptr) | 4 |

These are not bugs in existing features: bhc has no model of foreign memory
today. `Foreign.Ptr`, `Foreign.Storable` and `Foreign.Marshal.Alloc` are
name tables whose functions are stubs.

## What exists

- A strict `ByteString` (and `Text`) is a 32-byte header `[kind][data_ptr]
  [offset][byte_len]` followed by, or pointing at, its bytes
  (`stdlib/bhc-text/src/bytestring.rs`). The bytes do not move: the
  allocator never moves or frees anything (BHC-REVIEW-0001 §5.1).
- `stdlib/bhc-text/src/bytearray.rs` has a growable byte buffer
  (`[capacity][length][bytes]`) used to build ByteStrings.
- Machine words are 64 bits; `Int`, `Word`, `Word8` … `Int64` are words.

Because nothing ever moves, every address is stable for the life of the
program. That makes the GHC distinction between pinned and unpinned memory
moot for now, and keeps this design small.

## Proposal

### 1. `Ptr a` is an address word

`Ptr a`, `FunPtr a` and `IntPtr`/`WordPtr` are a machine word holding a
byte address. `nullPtr`, `plusPtr`, `minusPtr`, `castPtr`, `alignPtr`,
`ptrToIntPtr`/`intPtrToPtr` are arithmetic on it (codegen builtins, or
Haskell over `IntPtr`). `Eq`/`Ord`/`Show` compare and print the address.

### 2. `Storable` for the primitive types

`peek`, `poke`, `peekByteOff`, `pokeByteOff`, `peekElemOff`, `pokeElemOff`,
`sizeOf` and `alignment` at `Word8`–`Word64`, `Int8`–`Int64`, `Int`,
`Word`, `Char` (32-bit), `Double`, `Float`, `Bool` and `Ptr a`: loads and
stores of the element's width, widened to the word representation.
Dispatch is by the element type, which the occurrence's resolved type
gives, as `Data.Bits` does (`lower_bits_builtin`). A user `Storable`
instance (a record laid out by hand) is an ordinary class instance over
these.

### 3. Allocation

`malloc`, `mallocBytes`, `allocaBytes`, `alloca`, `calloc`, `free`,
`withForeignPtr`/`mallocForeignPtrBytes`: the runtime's allocator, which
does not move. `free` is a no-op until there is a collector, matching
`bhc_alloc`; `alloca*` allocate and do not reclaim.

### 4. ByteString internals

`Data.ByteString.Internal`'s `BS`/`PS` constructor views, `unsafeCreate`,
`mallocByteString`, `unsafeUseAsCString`, `unsafeUseAsCStringLen`,
`unsafePackCStringLen`, and `Data.ByteString.Unsafe`'s `unsafeIndex`: the
header's `data_ptr + offset` is the `Ptr Word8`; creating one allocates a
header and a buffer and runs the filler with its address. This is what
`binary`'s `Get.Internal` and `Builder` use.

### 5. `ByteArray#` primops (`primitive`, `os-string`)

`GHC.Exts`'s `ByteArray#` and `MutableByteArray# s`, with the primops
`primitive` uses: `newByteArray#`, `newPinnedByteArray#`,
`readXArray#`/`writeXArray#`/`indexXArray#` per element type,
`sizeofByteArray#`, `unsafeFreezeByteArray#`, `copyByteArray#`,
`byteArrayContents#`/`mutableByteArrayContents#`. Backed by the runtime's
byte buffers. Unboxed `State# s` threading is erased (the IO/ST machinery
already sequences effects). This is the largest step and comes last.

## Order and tests

1. `Ptr` and `Storable` at the primitive types, `malloc`/`alloca`;
   fixture against GHC (`allocaBytes`, `poke`/`peek` round trips,
   `plusPtr`, `castPtr`). `data-default` should then build.
2. ByteString internals; fixture (`unsafeUseAsCString` + `peekByteOff`,
   `unsafeCreate`). Then `binary`.
3. `ByteArray#` primops; fixture using `GHC.Exts` directly. Then
   `primitive`, `os-string`.

Each step: native e2e in both IO models, the pandoc chain, WASM.

## Risks

- **A future moving collector.** Everything here assumes addresses are
  stable. When a real collector arrives (BHC-REVIEW-0001 §5.1), memory
  handed to foreign code must be allocated pinned; the API above already
  separates `malloc`/`mallocByteString` from GC-managed values, so that is
  a change of allocator, not of interface.
- **WASM.** Linear memory has 32-bit addresses; `Ptr` there is an i32. The
  WASM backend is left alone at first; programs using these modules are
  native-only until it gets the same primitives.
- **Unsafe code is unchecked.** As in GHC, a bad `peek` reads garbage or
  crashes. bhc adds no checking.

## Implementation status (2026-11-25)

Step 1 is in, with fixture `tier3_io/foreign_ptr_storable`. Codegen has four
internal IO primitives, `$mem_alloc` (libc `calloc`), `$mem_peek`,
`$mem_poke` (an element code `size * 4 + kind`) and `$mem_free` (a no-op);
hir-to-core's `lower_foreign_builtin` maps the `Foreign.*` names to them
at the element type of each occurrence (`storable_layout`). A user
`Storable` instance is left to class dispatch. `data-default` now gets past
`Foreign.Ptr` and stops on `GHC.Generics`' placeholder representation types.
