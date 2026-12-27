# Changelog

All notable changes to BHC are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.36] - 2026-12-27

### Added

- `natVal` and `natVal'` from `GHC.TypeLits`/`GHC.TypeNats`, through
  `KnownNat` dictionaries: at a literal (`Proxy :: Proxy 42`), a type family
  that reduces to one, a `KnownNat n` constraint, and a `KnownNat`
  superclass over an associated type (`class KnownNat (SeedSize g) =>
  SeedGen g`), also across modules compiled separately. `random`'s
  `System.Random.Seed` builds and runs with hx.
- `typeOf`, `typeRep` and `Show TypeRep` from `Data.Typeable`, rendered as
  GHC does (`Maybe [Bool]`, `(Int,[Char])`, `Int -> Int`, `Proxy * Int`),
  with `typeRepArgs`, `typeRepTyCon`, `splitTyConApp` and `tyConName`
  (closure IO model).
- `Data.Functor.Reverse`, `Control.Applicative.Backwards`,
  `System.Posix.Types`, `Data.Array.Base` and `GHC.Arr`; `create`,
  `createAndTrim`, `mallocByteString` and `unsafeCreate` from
  `Data.ByteString.Internal`; `getNumCapabilities` and relatives from
  `Control.Concurrent`; `<&>`, `$>`, `<$!>` and `<**>`; `mapAndUnzipM`,
  `foldrM` and `foldlM` (closure IO model).
- `Control.Category` and `Control.Arrow` with their classes, so programs can
  define their own categories and arrows; `Kleisli`, `ArrowChoice`,
  `ArrowPlus`, `ArrowApply` and `ArrowLoop` (closure IO model). A knot tied
  through `loop` at functions still fails with `<<loop>>`.

- `GHC.Ix`, with `unsafeIndex` and `unsafeRangeSize`, also from `GHC.Arr`.
- `NonEmpty` is a type of its own with base's instances, and
  `Data.List.NonEmpty` has base's functions. It was another name for a list,
  so `toList`, `show` and pattern matches mixed the two up (closure IO model).
- `Data.Foldable1`.
- The functions of `Data.Map`, `Data.IntMap`, `Data.Set`, `Data.IntSet`,
  `Data.Sequence`, `Data.Text`, `Data.ByteString` and their `Strict`, `Lazy`
  and `Char8` versions that were missing (over 600, counted per module), in
  Haskell; and `bool` from `Data.Bool` (closure IO model).
- Arrow notation (`proc p -> cmd`) with `-<`, `-<<`, `do`, `let`, `if`,
  `case` and operators between commands, over any arrow. `rec` blocks, banana
  brackets and commands applied to arguments are refused (closure IO model).
- `forall` after an arrow without parentheses: `Int -> forall a. Show a => a
  -> String`.
- Record fields can be operators: `data V a = V { (<+>) :: a -> a -> a }`.
- Type synonyms with a context, as lens libraries use them (`type Lens s a =
  forall f. Functor f => (a -> f a) -> s -> f s`), in signatures, arguments,
  fields and class methods, also from another module (closure IO model).

### Changed

- Interface files (`.bhi`) record operator fixities and the equations of
  type families, what derived `Read` needs to know of a type, and the
  `forall`s and contexts of arguments, fields and synonyms; their version is
  9, so modules compiled by an earlier bhc are compiled again.

### Fixed

- `succ` and `pred` at `Double` and `Float`, also inside a polymorphic
  `Enum a` function, add or subtract one. Ranges written inside such a
  function (`up a b = [a .. b]` at `0.5`) are still wrong at fractional types.
- `atan2` follows GHC's definition: `atan2 1 2` differed in the last digit,
  and the results at infinities and signed zeros differed.
- `sqrt (2 :: Int)` and `truncate "x"` are reported as `No instance for
  Floating Int` and `RealFrac [Char]` again, not as missing `Fractional`
  instances.
- `Data.Functor.Identity` shows and reads like base's
  (`Identity 3`), and has `Foldable`, `Traversable`, `IsString` and the
  numeric, `Enum`, `Semigroup` and `Monoid` instances of its
  argument.
- `newtype W a = W a deriving (Num, Fractional, Semigroup, …)`: the instance
  of a newtype over its type parameter is written out, for `Semigroup`,
  `Monoid`, `Num`, `Real`, `Integral`, `Fractional`, `Floating`, `RealFrac`
  and `Enum`. `W "a" <> W "b"` did not compile and `W 1 / W 4` printed the
  bits of a `Double` (closure IO model). `Ix` and `Bounded` there, and
  enumerations at a fractional type inside such an instance, are still wrong.
- A function with a `Floating`, `RealFrac` or `RealFloat` constraint, or a
  local one that computes with fractional numbers, called with an integer
  literal (`h :: Floating a => a -> a; h 9`) printed garbage.
- `Rational` inside user functions, with literals, folds, powers, comparisons
  and enumerations: it crashed or printed addresses, and `1.5 :: Rational`
  printed `1.5`. Numerators and denominators still overflow beyond 64 bits.
- A superclass with a kind annotation (`class Typeable (g :: Type) => Gen g`)
  is found again: `typeOf (Proxy @g)` showed `Bool` for `Proxy * Bool`.
- A recursive function at a newtype's `Functor`, `Applicative` or `Monad`
  could return an unevaluated result as if it were the value: `fmap (+ 1)
  (step (n - 1) x)` printed an address. So could a function that returns its
  argument unchanged at a newtype.
- Arguments and fields of a type like `forall a. Num a => a -> a` from
  another module received no evidence for the constraint, and a numeric
  lambda given for one computed at `Int` whatever the type; selectors, record
  construction and updates of such fields did not work (closure IO model).
- A name re-exported with `module M` could get the type of an unrelated name
  in a program compiled from all its modules at once.
- Functions with `Foldable t =>` took every container for a list: at a tree,
  a `Map`, a pair, `Maybe` or a newtype they crashed or gave a wrong answer.
  They now receive the container's own `Foldable` evidence (closure IO
  model). So do functions and classes with `Traversable t =>` and `Functor t
  =>` at those types.
- `traverse` at a type that derives `Traversable` in another module did not
  compile. Derived `Functor`, `Foldable` and `Traversable` of a type with a
  container variable (`data Rose t a = Rose a (t (Rose t a))`) did not use
  that container's instance: `sum` was 0.
- In an instance with two `Functor` constraints (`instance (Functor f, Functor
  g) => Functor (Product f g)`), `fmap` at either used the second, and
  crashed; `Applicative` and `Monad` likewise.
- `.` or `id` of the Prelude inside an instance of `Category` called the
  instance's own method and never returned.
- Constructors through an import alias (`Maybe.Just`, `Ord.LT`) were not in
  scope.
- In a program that imports `Data.List.NonEmpty`, `xor` from `Data.Bits`
  called the `xor` of that module, and crashed.
- A separately compiled module with a type named like one of the bundled
  library, such as `Tree`, could use the library type's instances.
- Operations on a `Map` or `Set` in a function that knows its key type only
  by `Ord k =>` compared strings, tuples and other boxed keys by address:
  `M.insert` made a second entry, `M.member` was `False`. `M.delete` there
  was the list function `delete`, and crashed. `mapKeys` did not join the
  keys it made equal.
- `maybe`, `either`, `fromMaybe`, `fromLeft`, `fromRight`, `findWithDefault`,
  `insertWith`, `foldr`, `foldl` and `flip` raised an `error` argument that
  they did not use.
- `==`, `<` and `compare` of lazy `Text`, and of strict and lazy
  `ByteString`, compared addresses in places; `show` of them printed an
  address, or `\65533` for bytes above 127. `import Data.Text.Lazy (Text)`
  meant the strict `Text`.
- `lookup`, `member` and `insert` on a `Map` with a lazy `Text` key written
  in place (`M.lookup (L.pack "k") m`) read the key as a strict `Text`,
  past the end of the object: a crash on Linux.
- The bytes of a `ByteString` are `Word8`. They were typed `Int`, so
  arithmetic on them did not wrap and some correct programs were rejected.
- Constructors with built-in class contexts (`data Shown = forall a. Show a
  => Shown a`, and GADTs) keep the evidence for their fields, and `==`,
  `compare` and `show` find evidence through superclasses at any depth.
  They printed or compared addresses.
- `lookup` at a key type known only by `Eq k =>` always gave `Nothing`.
- `show`, `==`, `compare` and their relatives at a known type, in a function
  with a `Show b`, `Eq b` or `Ord b` constraint, used `b`'s instance:
  `show (n :: Int) ++ show b` crashed or printed an address.
- `read`, `readMaybe` and `reads` at a type variable (`Read a => String ->
  a`) or at a type containing one (`Maybe [a]`) read everything as an `Int`.
  A type with a hand-written `Read` instance is now read inside lists, tuples
  and derived instances too, and derived `Read` respects precedence.
- A class method's own constraints (`render :: Show a => t a -> String`) are
  passed to its default and to instances for `Show`, `Eq`, `Ord`, `Read` and
  `Typeable` as well. Results were wrong, or the program crashed.
- A method of an imported class named like a builtin (`maximum`) was called
  with its dictionaries in the wrong order.
- `show` and `print` of a tuple, list or `Maybe` that a method of a class
  variable returns printed an address.
- Derived `Read` and `Show` of imported types know the constructors' fixities
  and field names, also from interface files, and derived `Read` reads
  constructors declared infix.
- `sequence`, `sequence_`, `mapAccumL`, `mapAccumR` and `concatMap` work at
  any container, and `traverse`, `mapM` and `for` at `Map` and `IntMap` in
  any applicative.
- `++`, `concat`, `concatMap`, `scanl`, `scanl1` and `tails` stop where their
  input is not evaluated yet, so they work on infinite lists.
- A list defined by a function that reads it (`primes = 2 : filter isPrime
  [3 ..]`) overflowed the stack.
- `foldMap` with two recursive calls crashed when the results were lists.
- Bang patterns force their argument in function clauses, lambdas, `case`,
  `do` and `let`, and lazy patterns do not; `let (a, b) = …` evaluates its
  right-hand side only when a variable of it is used. A bang inside a pattern
  binding (`let (a, !b) = …`) is still ignored.
- Pattern bindings can be recursive: `let (xs, ys) = (1 : ys, 2 : xs)`.
- The variables of a pattern binding without a signature have the types of its
  right-hand side: `(c, d) = (True : d, 3 :: Int)` compiled and crashed.
- `take`, `splitAt`, `takeWhile`, `span`, `break`, `dropWhile`, `zip`,
  `zipWith`, `isPrefixOf`, `elem`, `find`, `lookup`, `any`, `all`, `and`, `or`
  and others no longer evaluate the rest of a list once they have their
  answer: `take 2 (1 : 2 : undefined)` is `[1,2]`.
- Instances over `MonadPlus m =>` pass its dictionary.
- `stimes` in an instance knows its count's type: it took an `Integer` for a
  machine word, and `genericReplicate` in it did not compile. base's default
  `stimes` takes a count of any integral type.
- `type instance` of a type family that another module declares is used.
- Standalone type families (`type family F a where …`, `type instance F Int =
  Bool`) reduce in modules that import them from separately compiled ones.
- A method of an imported class with the same name as a builtin (`first` of
  `Control.Arrow`) could not call itself inside an instance.
- A name imported from a module of the program keeps its own type when a
  builtin has the same name (parsec's `optional`, which returns `()`), and a
  name exported without a qualifier is never taken for one from an
  `import qualified` (pandoc-types' `(<>)`).
- `foldM`, `foldM_`, `filterM` and `ap` in a function over any monad
  (`Monad m =>`) returned garbage or crashed at every monad but `IO`; so did
  `void` under `Functor f =>`, and a point-free `filterM p`.
- `foldM` and `foldM_` over a `Map`, a `Set` or a `Maybe` crashed.
- Functions over any functor or monad work at `Either` and at functions, and
  over any functor at pairs: there was no dictionary to pass, and the results
  were garbage.
- `<*>`, `<*`, `*>`, `>>=`, `=<<`, `<$`, `join` and `void` passed as values at
  `Maybe`, lists or `Either` (`zipWith (<*>) fs xs`) ran `IO`'s version.
- `pure = MaybeT . return . Just`, and `fmap = liftM` or `liftA` in an
  instance, as hand-written transformers have them, crashed.
- All operator sections, tuple sections and `\case` functions of a module
  shared one argument type, so `(Just 'q' <*)` could be compiled for an `Int`
  argument because of a `(+ 1)` elsewhere.
- `flip`, `uncurry`, `foldl`, `on`, `zipWith` and others used as values with a
  composed function (`map (flip (f . g))`) gave wrong results or crashed.
- `<|>`, `empty`, `many`, `some` and `optional` work under `MonadPlus m =>`,
  and `optional`, `some` and `many` at `Maybe` and lists.
- `when` and `unless` at `Maybe`, `Either` and lists, and `sequenceA_` at any
  applicative; results of `*>`, `<*`, `foldM_` and `optional` print correctly
  when the name comes from an import.
- `module M (C.choice) where import qualified N as C`: modules compiled
  separately against `M` could not find the function.
- A qualified `Data.List` name (`L.\\`, `L.insert`, `L.union`) is the list
  function even when a container's function of that name is imported bare.
- `Data.Map.difference`, `\\`, `intersection` and `intersectionWith` accept
  maps whose values have different types.
- Operators keep the fixity their module declares when another module uses
  them, also from interface files and class bodies. An imported `infixr 4`
  operator was read as `infixl 9`, and so were several of base's and
  containers' own (`2 % 3 * 3 % 4`, Data.Map's `\\`).
- A function constrained by `Functor f` alone got no dictionary, and its
  `fmap` returned garbage at `Maybe` and at lists.
- With two functors in one signature (`(Functor f, Monad m) =>`,
  `(Monad m, MonadPlus f) =>`) a method could take the other one's
  dictionary and crash.
- A class default that is just a superclass method (`(>>-) = (>>=)`) and a
  superclass reached through a user class at `Maybe` crashed.
- A standalone type family in a class method's type is reduced when the
  instances are checked; the instance was rejected before.
- A local name that shadows a Prelude or library function (`try`, `lookup`)
  is the local one; some uses ran the library function.
- A top-level pattern binding sees its `where`.
- A local function with several clauses was dropped and ran as a stub in the
  `where` of a `case` alternative, and in a `where` inside a `do` block's
  `let`. A clause with a `where`
  whose guards all fail now falls through to the next clause.
- `fromException`, `toException` and `cast` work from an `Exception e`
  constraint, not only at a known type.
- `genericTake`, `genericDrop`, `genericIndex`, `genericLength` and their
  relatives work at any numeric type, `Integer` counts beyond 64 bits
  included.
- `asum`, `msum`, `mfilter`, `>=>`, `<=<` and `<|>` are typed over any
  monad or `Alternative`, not one fixed container.
- Arithmetic and conversions of a numeric newtype over another numeric
  newtype wrap to the innermost type.
- An instance context over an applied variable
  (`Show (f a) => Show (Rv f a)`) gets its dictionary.
- A copy of a function made at `Integer` called a helper at `Integer` too
  where the source uses `Word64` (random's `uniformIntegralM`).
- With Data.Ratio imported, `(1 % 2) / (1 % 3)` printed a meaningless
  Double: `%` had no result type there.
- `pure` and `return` passed as a value under `Alternative m`
  (`maybe empty pure v`) returned garbage.
- `>=>` and `<=<` can be passed as values.
- Local functions with signatures that call each other at another type than
  their own are accepted.
- Parsing: bang, lazy and list patterns at the start of a
  top-level definition or left of an infix one, pattern
  bindings with an infix constructor, infix constructor declarations in
  backticks, `module M (module M, …)`.

- `f @g` inside an instance method, with ScopedTypeVariables, is the
  instance's own `g`. It was the variable every signature of the module
  writing `g` shares; unifying it bound them all, so another function's
  `typeOf (Proxy @g)` lost its `Typeable g` and `natVal` at `Size g` did
  not reduce (random's `seedGenTypeName`, compiled module by module).
- A type-level number in a module's interface (`type SeedSize SMGen = 16`)
  was written as an unknown type, so an importing module could not reduce
  the family.
- An ambiguous function applied to type arguments (`size @A` for `size ::
  forall g. Gen g => Int`) gets its dictionaries from them.
- `cast` compares full type representations, not hashes of them, which
  could collide and take two different types as equal.

- `fold` works over any `Foldable`: it was typed `[m] -> m`, so
  `fold (Just "abc")` and `fold` of a Map, Set, pair or user `Foldable`
  were rejected as type errors.
- `x ^ n` and `x ^^ n` whose exponent has the program's own `Integral`
  instance (`3 ^ D 4` for `data D = D Integer`, or `Natural`) convert it
  with its `toInteger`; the builtin read the constructor as a machine word
  and crashed (closure IO model).
- An integer literal out of a narrow type's range wraps to its width, as in
  GHC: `300 :: Word8` printed `300` instead of `44`, `200 :: Int8` printed
  `200` instead of `-56`, and the pattern `f 300` at `Word8` never matched
  `44`.
- A function with no signature that uses `/` or `recip` keeps its
  `Fractional` constraint: `avg xs = sum xs / fromIntegral (length xs)`
  printed `2` for `avg [1,2,3,4]`, `half x = x / 2` printed `half 5` as a
  Double's bits, and `recipPlus x = recip x + 1` crashed (closure IO model).
- `Foldable` and `Functor` on pairs act on the second component, as in GHC:
  `elem 2 (1, 2)` was `False`, `sum ((), 5)` was `0`, `maximum (3, 9)`
  crashed, `mapM_ print (k, v)` printed nothing and `fmap` over a pair
  segfaulted.
- A call at a fixed-width type inside a function used at `Integer`
  (`pairM (10 :: Word64)` in `drawn :: (Integral a, Monad m) => a -> m a`)
  returned garbage: specializing the function at `Integer` retyped the
  `Num Word64` dictionary's operations to the call's type, and its `+` ran
  as `Integer`'s on machine words.
- `Natural` literals were bare machine words: `print (5 :: Natural)`
  crashed. They go through `Natural`'s `fromInteger`, and `Natural` has
  base's `Real`, `Enum` and `Integral` instances (`div`, `quotRem`,
  `toInteger`, `[3 .. 6]`, `succ`).
- A hand-written `Enum` instance was never called: `succ (N 9)`,
  `fromEnum (N 41)` and `[N 3 .. N 5]` ran the builtins on the constructor
  and crashed. Its methods are used at its type, and `succ`/`pred` it leaves
  out are `toEnum (fromEnum x ± 1)`.
- `fromIntegral`/`realToFrac` into a type with its own `Num`/`Fractional`
  instance (`fromIntegral (5 :: Int) :: Natural`) returned the machine
  number unconverted; they call the instance's `fromInteger`/`fromRational`.
- An instance method written as a use of a function with a `Num` constraint
  (random's `uniformRM = unsignedBitmaskWithRejectionRM` at `Word64`) was
  rejected in 0.2.35 with `No instance for … Int`: the constraint's
  variable was defaulted to `Int` before the method was matched with the
  class's type. It is now matched first.
- `print` of a `Float` returned by a polymorphic function (`print (idP
  0.25)`, `print (twice 1.25)` with `twice :: Num a => a -> a`) printed the
  bits of a `Double` as an integer.

## [0.2.35] - 2026-12-15

### Added

- `Real` and `Integral` dictionaries are passed, as in GHC
  (spec/BHC-BRIEF-0011): an `Integral a =>` or `Real a =>` function takes
  `a`'s dictionary, and the class methods, `fromIntegral`, `realToFrac`,
  `toRational`, `even`, `odd`, `gcd` and `lcm` at `a` use it, as do the
  `Num` methods and literals (its `Real` field holds `Num`) and `==`/`<`
  (it holds `Ord`). Integer literal patterns at `a` (`collatz 1 = 0`,
  ``case n `mod` 3 of 0 -> …``) are tested with the dictionary's `==` and
  `fromInteger`, and a local function with one (`go acc 0 = acc`) takes its
  own dictionaries. `half :: Integral a => a -> a` and `digits`, `gcd`,
  `collatz` and the like work at a user type (they computed on its
  constructor's address). A user instance gets `Integral`'s class defaults
  for the methods it leaves out.
- `Fractional` dictionaries are passed, as in GHC
  (spec/BHC-BRIEF-0011): a `Fractional a =>` function takes `a`'s
  dictionary, its `Num` dictionary first, and `/`, `recip`, `fromRational`,
  `realToFrac`, fractional literals and the `Num` methods at `a` use it, so
  `avg :: Fractional a => [a] -> a` works at a user type (it divided two
  constructors' addresses). A user instance defining only `/` or `recip`
  gets the other from the class default, and an instance with a context
  (`instance Fractional a => Fractional (V a)`) is used through its
  dictionary, literals at its type too.
- `Data.Map`'s `lookupMin`, `lookupMax`, `findMin`, `findMax`,
  `deleteMin`, `deleteMax`, `minView`, `maxView`, `minViewWithKey`,
  `maxViewWithKey`, `partition`, `foldr'`, `elemAt`, `restrictKeys`,
  `withoutKeys`, `unionsWith` and `lookupLT`/`lookupGT`/`lookupLE`/`lookupGE`
  (out of scope, or stubs that failed to compile).
- `import M qualified as X` (ImportQualifiedPost), an `SCC` pragma before an
  expression, a `(.., P)` export or import subspecification, and a
  parenthesised infix definition with further arguments, ``(x `op` y) z =``.
- `Data.List`'s `genericLength`, `genericTake`, `genericDrop`,
  `genericSplitAt`, `genericIndex` and `genericReplicate`, where the integral
  type is known; at a type variable they still fail to compile.
- `sconcat` at a type variable, and `foldr1`, `foldl1`, `any`, `all`, `and`,
  `or`, `find`, `concat`, `concatMap`, `notElem`, `maximumBy` and `minimumBy`
  through a qualified `Data.Foldable`.
- `-DNAME(args)=body` defines a function-like macro, so a package manager
  can pass `MIN_VERSION_<pkg>(major1,major2,minor)` for each dependency (hx
  does, hx#90).
- `?callStack`, the implicit parameter `HasCallStack` stands for, is the
  (always empty) `callStack`; `GHC.Stack.Types` and `prettySrcLoc` exist.
- `Control.DeepSeq`'s `$!!` and `rwhnf`.
- `Data.Word`'s `byteSwap16`/`32`/`64`, `Control.Applicative`'s
  `WrappedMonad`, `Data.Semigroup`'s `stimesMonoid`, `stimesIdempotent` and
  `stimesIdempotentMonoid` (closure IO model), and `Data.ByteString`'s
  `foldl'`, `foldl` and `foldr`. integer-conversion builds.
- `Data.Typeable`'s `cast`, `gcast`, `gcast1` and `gcast2` (#185): a
  `Typeable` dictionary is passed, and is the type's runtime
  representation, which they compare; decided at compile time where both
  types are known. Where a type variable has no `Typeable` dictionary in
  scope they still fail to compile rather than guess.
- `Data.Ord`'s `Down` (also through `GHC.Exts`), with `getDown` (closure
  IO model). vector builds.
- `Control.Exception`'s `catches` and `Handler`, and `GHC.Stack`'s `SrcLoc`
  with its fields (closure IO model; HUnit builds).
- Higher-rank constrained arguments: a constructor field or function
  parameter of type `forall vs. C => t` (vector's `Chunk Int (forall m.
  (PrimMonad m, Vector v a) => … -> m ())`) takes the constraints'
  dictionaries where a value is given for it and is passed them where it is
  used. Its class methods reached code generation as stubs. Within one
  module for now.
- The rest of `RealFloat` in the Prelude: `floatRadix`, `floatDigits`,
  `floatRange`, `exponent`, `significand` and `scaleFloat`, at `Double` and
  `Float` (tagged's `RealFloat (Tagged s a)` instance).
- `Data.Bits`' `shift`, `rotate`, `rotateL` and `rotateR` (all were stubs),
  `isSigned` and `bitSizeMaybe`.
- A wildcard in a type application (`fromIntegral @_ @Int`) leaves that
  type to inference; it failed to parse.
- bytestring's `Builder` is a `Semigroup` and `Monoid` (`<>`, `mempty`,
  `mconcat`), and each encoder has its own argument type (`word16BE ::
  Word16 -> Builder`, `charUtf8 :: Char -> Builder`, …; all were `Int`).
  `Data.ByteString.Builder.Prim` (fixed and bounded primitives as the
  `Builder` they produce) and `Data.ByteString.Builder.Extra` exist.
- `Data.Int`'s `Int8`–`Int64` have their `Num`, `Eq`, `Ord`, `Show`,
  `Enum`, `Bounded` and `Integral` instances; `5 :: Int64` did not check.
- `GHC.Float`'s `castWord64ToDouble`, `castDoubleToWord64`,
  `castWord32ToFloat` and `castFloatToWord32`.
- `Data.Functor.Const`, also imported through `Control.Applicative
  (Const (..))`; `Data.Complex` (its values are wrong at run time until
  #186, a cross-module bug); `getPOSIXTime`, `getCPUTime` and
  `cpuTimePrecision` from the system clocks. With them, `assoc` builds
  through hx.
- `Show` with precedence (BHC-BRIEF-0006): `showsPrec`, `shows`,
  `showSpace`, `showString`, `showChar` and `showParen` work as in base. An
  instance that defines only `showsPrec` prints through it (it printed an
  empty line, or an address inside `Just`), and `showsPrec 11` of a builtin
  type parenthesizes negatives and applications as GHC does. `showChar` is
  now `Char -> ShowS`, as in base (it was `show` for `Char`).
- `Data.List` re-exports the Prelude's list functions (`Data.List.sum`,
  `L.maximum`), also in a module that defines a function of the same name.
- `Read` with precedence (BHC-BRIEF-0006 step 4a): `readsPrec`,
  `readParen` and `lex` (Haskell 2010's lexer, in the runtime). A
  hand-written `readsPrec` instance built from them works, and `read`,
  `reads` and `readMaybe` at its type go through it; `readsPrec` at a
  builtin or derived type reads a parenthesized value (`(-4)`). With them,
  `splitmix` builds through hx.
- `Data.Bits`: `finiteBitSize`, `bitSize`, `countLeadingZeros`,
  `countTrailingZeros`, `popCount`, `zeroBits`, `bit`, `testBit`,
  `setBit`, `clearBit`, `complementBit`, `unsafeShiftL`/`unsafeShiftR`, at
  the argument type's width; `shiftR` at a `Word` type is a logical shift.
  The class functions are polymorphic (they were `Int -> Int`).
- `properFraction` (its integral part an `Int`), `unzip3`, `foldl1'`, and
  `asTypeOf`; `recip` at any `Fractional` type, also in polymorphic code.
- `mappend` at a type whose `Monoid` instance does not define it is the
  type's `<>`, as base's default.
- A function written without a type signature is exported from a module
  compiled with `-c`, with its inferred type; importers could not find it.
- A quantified constraint (`(forall a. Eq a => Eq (t a)) =>`) in a class or
  function context parses; it is dropped, as bhc does not reason with it.
- A view pattern whose function is a lambda (`((\() -> True) -> False)`)
  parses.
- A list pattern binding (`[x, y, z] = take 3 xs`) and an infix definition
  whose left operand is an as-pattern (`` c@(P a) `op` b = … ``) parse.
- `readHex`, `readOct` and `readDec` at the machine-word types;
  `showHex`/`showOct` at any of them (they were `Int`-only); `pi` at any
  `Floating` type; a bundled `Data.Fixed` with `div'`, `mod'` and `divMod'`
  (constrained to `RealFrac`, the integral results an `Int`).
- A function generic over `MonadFail m` takes its `MonadFail` dictionary,
  so `fail` (and `return`, through its `Monad` superclass) work at `Maybe`,
  lists, `IO` and user monads; `fail` there was an unimplemented stub. With
  it, `colour` builds through hx.
- `Text.ParserCombinators.ReadP` and `Text.ParserCombinators.ReadPrec`
  (BHC-BRIEF-0006 step 4b), as bundled Haskell: base's combinators and
  result order, `readP_to_S`, `readPrec_to_S`, `prec`/`step`/`reset`.
- `#include "MachDeps.h"` defines GHC's machine-dependency constants
  (`SIZEOF_HSINT`, `WORD_SIZE_IN_BITS`, …) for a 64-bit target.
- Foreign memory, step 1 of spec/BHC-BRIEF-0007: `Foreign.Ptr` (`Ptr` as an
  address; `nullPtr`, `castPtr`, `plusPtr`, `minusPtr`, `alignPtr`,
  `ptrToIntPtr`, …), `Foreign.Storable` (`peek`/`poke` and the
  `ByteOff`/`ElemOff` forms, `sizeOf`, `alignment`) at the integral,
  floating, `Char`, `Bool` and pointer types, and `Foreign.Marshal.Alloc`
  (`malloc`, `mallocBytes`, `calloc`, `alloca`, `allocaBytes`, `free`).
  Memory never moves and is not freed yet. `Foreign.C.ConstPtr` exists.
- `Data.ByteString.Unsafe` (`unsafeTake`, `unsafeDrop`, `unsafeIndex`,
  `unsafeHead`, …, `unsafeUseAsCString`, `unsafeUseAsCStringLen`) and
  `Data.ByteString.Internal.accursedUnutterablePerformIO`, also through a
  module that re-exports them; strict `splitAt` and `concat`. `some`/`many`
  reach an `Alternative` instance's own definitions.
- `Data.ByteString.Lazy.Internal`: the lazy ByteString's `Empty` and `Chunk`
  constructors (in patterns and expressions), `chunk`, `foldrChunks`,
  `foldlChunks`, `defaultChunkSize`, `smallChunkSize`; strict `break` and
  `span`. `Foreign` re-exports `Foreign.Ptr`, `Foreign.Storable`,
  `Foreign.Marshal.Alloc` and `Data.Bits`.
- `Data.Array`, `Data.Array.IArray`, `Data.Array.Unboxed` and `Data.Ix`, as
  bundled Haskell (they were stubs): arrays over any `Ix` index (integral
  types, `Char`, `Bool`, tuples), `listArray`, `array`, `accumArray`, `(!)`,
  `(//)`, `accum`, `ixmap`, `amap`, `Functor`/`Foldable`/`Eq`/`Ord`/`Show`.
  Indexing is O(log n) (an `IntMap` underneath). Closure IO model only.
- `decodeFloat` and `encodeFloat`, at `Double` and `Float`.
- `Storable` is dictionary-passed: a `Storable a =>` function (binary's
  `getPtr`) reads and writes at whatever type it is used at, and a user
  `Storable` instance works through it; its instance bodies are checked.
- `Data.ByteString.Short` (`toShort`, `fromShort`, `length`, `null`,
  `empty`, `pack`, `unpack`, `index`); `Data.Fixed`'s `Fixed` type; the
  containers' `fromDistinctAscList`/`fromAscList` and `IntSet`/`IntMap`
  `toAscList`; `unsafeShiftL`, and `unsafeShiftR` at the signed types.
- A kind signature inside a type, `TypeRep (a :: k)`, parses (and is not
  checked).
- A `default (…)` declaration is accepted, with a warning that bhc still
  defaults to `Integer` and `Double`; it failed to parse.
- `Show` at a type variable is passed as a dictionary (spec/BHC-BRIEF-0011,
  closure IO model): a `Show a =>` function in a library, `showsPrec` used
  as a value, and a user class's instance with a `Show` context
  (`instance Show c => GShow (K1 i c)`) show at the right type. The
  dictionary carries the type's descriptor; at a concrete type nothing
  changes.
- `Eq` and `Ord` at a type variable are passed as dictionaries too
  (spec/BHC-BRIEF-0011 step 2, closure IO model): an `Eq a =>`/`Ord a =>`
  function in a library, `compare` at a type such as `[Maybe a]`, `==`
  under only an `Ord a` context, and a user class's instance with an `Eq`
  context.
- An `Alternative` context in an instance is passed as a dictionary
  (spec/BHC-BRIEF-0011 step 3, closure IO model), so `Data.Monoid`'s `Alt`
  is base's `Alternative f =>` instance and works at any `Alternative`, a
  user parser included, not only `Maybe` and lists. The preprocessor
  defines `__BHC_IO_CLOSURE__` under the closure IO model.
- `Data.Functor.Classes` (closure IO model): `Eq1`, `Ord1`, `Show1`,
  `Read1` and their binary forms, with the instances for `Maybe`, lists,
  `Either`, pairs and `Identity`.
- `Data.Tree` (closure IO model), as containers': `Tree`/`Forest`,
  `flatten`, `levels`, `foldTree`, `unfoldTree`, `drawTree`.

- `Type.Reflection` and `Type.Reflection.Unsafe` (closure IO model):
  type-indexed `TypeRep` with `Con'`/`App`/`Fun`, `SomeTypeRep`,
  `eqTypeRep`/`HRefl`, `splitApps`, `TyCon` and `KindRep`. `typeRep` is
  an error (bhc has no `Typeable` evidence). With `GHC.Fingerprint`'s
  `Fingerprint`, and `GHC.Exts`' `RuntimeRep`, `VecCount`, `VecElem` and
  `Levity`, binary builds.
- `Data.Void`, `liftM3`, `liftM4`, `liftM5` and `liftA3` are implemented
  (they were stubs), and `Data.Semigroup` has `WrappedMonoid`.
- `Data.ByteString.hGet` and `hGetContents` (strict) read from a handle;
  `openBinaryFile` and `withBinaryFile` open files as `openFile` and
  `withFile` do.
- `unsafeCoerce` is implemented (the identity).
- The preprocessor rescans a macro's expansion for further macros
  (`#define PUTSUM(W) GUARD(W) = …`).
- `ReadPrec`-based `Read` (closure IO model): `Text.Read.Lex` (`Lexeme`,
  `lex`, `expect`, `readIntP` …); `GHC.Read`'s `lexP`, `expectP`,
  `parens`, `paren`, `list`, `choose`, `readField`, `readNumber`,
  `readListDefault` and `readListPrecDefault`, also through `Text.Read`;
  `readPrec` and `readListPrec` as functions over `readsPrec`.
  `Data.Functor.Classes`' `Read1`/`Read2` have `liftReadPrec` and
  `liftReadListPrec`, with `readPrec1`, `readData`, `readUnaryWith`,
  `readBinaryWith` and the `…Default`s. `ReadP` and `ReadPrec` are
  `Alternative` and `MonadPlus`. `GHC.Show`'s `appPrec`, `appPrec1`,
  `showSpace`, `showCommaSpace` and `showList__`.
- `Read` at a type variable is dictionary-passed (BHC-BRIEF-0011):
  `readsPrec` in a `Read a =>` function, in another module too, reads at
  the caller's type. It read every type as `Int`.
- `GHC.Generics`' `V1` and `URec` (`UAddr`, `UChar`, `UDouble`, `UFloat`,
  `UInt`, `UWord`); `M1`, `K1`, `Par1`, `Rec1` and `Comp1` are newtypes, as
  in base.
- `coerce` is implemented (the identity: newtypes are erased).
- GHC's comparison primops (`==#`, `eqChar#`, `<=##`, … and `isTrue#`)
  answer an `Int#` as in GHC; `Char#`, `Int#`, `Double#`, `Float#` and
  `Word#` in a type mean their boxed types, `Addr#` is `Ptr ()`, and
  `Ptr`'s constructor is the identity on it.
- `module P` in an export list re-exports what the imports under the alias
  `P` bring (`import Data.Functor.Classes as P`).
- `newtype (:.:) f g p = …`: a newtype named by an operator parses.
- With these, `base-orphans` and `transformers-compat` build through hx.
- GHC's state-token primops (closure IO model, BHC-BRIEF-0007 step 3):
  `GHC.PrimState` gives `State#`, `MutVar#`, `MVar#`, `ByteArray#`,
  `MutableByteArray#`, `Array#`, `SmallArray#` and their primops
  (`newByteArray#`, `readIntArray#`, `copyByteArray#`, `newArray#`, …, per
  element type) under bhc's boxed approximation, through `GHC.Exts`,
  `GHC.Base` and `GHC.Prim`. The `IO` and `ST` constructors and patterns
  convert to and from state transformers (`IO (\s -> …)`, `internal (IO
  p) = p`). New modules: `GHC.ST`, `GHC.IO`, `GHC.ForeignPtr`,
  `Foreign.ForeignPtr` (and `.Unsafe`), `Foreign.StablePtr`,
  `Foreign.Marshal.Utils`, `Data.Array.Byte`, `Data.Proxy`, `GHC.IsList`
  (`IsList` is a real class), `Control.Monad.ST.Lazy`,
  `Control.Monad.Trans.Select`, `.Writer.CPS`, `.RWS` and `.RWS.CPS`;
  `Data.Data`'s `DataType`/`Constr` and their functions; `build`,
  `augment`, `oneShot`, `errorWithoutStackTrace`, `liftA2` at a type
  variable, `sconcat`/`stimes` at a user type.
- Type families: an associated type of an imported instance reduces
  (interfaces carry the equations); a family application waits for its
  argument when the binding's signature fixes it later; `m ~ ST
  (PrimState m)` is solved as GHC flattens; two applications of one family
  no longer make their arguments equal (families are not injective).
- Parsing: kinded `forall` binders (`forall (m :: Type -> Type).`),
  `deriving instance C a => C (T a)` and deriving strategies, `type role`,
  a pattern signature in a `do` bind, `let` in a guard (plain bindings),
  `(##)`, unboxed tuples in nested layouts, a lone `?` operator, a
  qualified name with a MagicHash suffix (`GHC.Exts.setByteArray#`),
  Template Haskell quotes (`[| … |]`, `[|| … ||]`, a value that fails if
  used), a `#define` continued with `\`, and a macro call over several
  lines.
- A `foreign import` is a function other modules can import (interfaces
  export it; it compiles to a wrapper of the C call), and its entity string
  may name a header (`"stdlib.h labs"`).
- With these, `primitive` builds through hx.
- ShortByteString as GHC code uses it: the `SBS` constructor and pattern
  (copying views over a byte array), `Data.ByteString.Short.Internal`,
  bytestring's whole short-string API (the strict builtins where bhc has
  one, the rest over lists), and Eq, Show, Semigroup and Monoid; the strict
  ByteString's `<>` and `mempty` work too.
- `assert`, `Foreign.Marshal.Array`, `reallocBytes`, the
  `indexWord8ArrayAs…#` primop family and `Data.Foldable.foldr'`.
- A failed pattern match names its module ("Non-exhaustive patterns in M
  at bytes …").
- GHC's text codecs: `GHC.IO.Buffer`, `GHC.IO.Encoding` (`.Types`,
  `.Failure`, `.UTF8`, `.UTF16`) and `GHC.Foreign` (`peekCStringLen`,
  `withCStringLen`, …); `System.IO` also exports `utf16le` and friends.
  The process encodings are UTF-8 and a codec's state is `()`.
- `Data.Type.Coercion`; base's exception types are `Exception` instances;
  `CString`/`CStringLen` are the synonyms they are in base; `import Foreign`
  re-exports `Foreign.Marshal.Array`.
- Record pattern synonyms (`pattern P {f} <- C f where …`), with their
  field selectors.
- CPP: `#include "file"` is read from the including file's directory and
  preprocessed with the current macros.
- With these, `os-string` builds (11 modules; through hx it needs hx's fix
  for imports in `#include`d files, arcanist-sh/hx#96) and its
  `encodeUtf`/`decodeUtf` round-trip.
- GHC's `Word#`/`Int#` arithmetic and bit primops (`timesWord2#`, `xor#`,
  `byteSwap#`, shifts, narrowing, `popCnt#`, `clz#`, …) in `GHC.PrimOps`.
- bytestring's `BS` constructor and pattern (copying views over a
  `ForeignPtr`); a constructor view may have several fields.
- `newtype instance` declarations (as `data instance`).
- ghc-bignum's `Integer` constructors `IS`/`IP`/`IN` (partial views),
  `GHC.Num.BigNat`, `GHC.Num.Natural`/`Numeric.Natural` (GHC's
  representation; arithmetic through `Integer`); text's `Text arr off len`
  and `Data.Text.Array`. A constructor view may be partial.
- `Data.Functor.Compose`/`Sum`/`Product` (compile only: Functor and
  Foldable are not yet dictionary-passed at a type variable), `Data.Tuple`'s
  `Solo`, `GHC.Fingerprint.Type`, `typeRepFingerprint`,
  `System.Mem.StableName`, `GHC.Conc.Sync.fromThreadId`, `isIEEE`,
  `isDenormalized`, `isNegativeZero`; strict container folds
  (`Map.foldlWithKey'`, `Set.foldl'`, `IntSet.foldl'`, …) and
  `foldrChunks` for lazy ByteString and Text.
- Unboxed sums (`(# a | #)`, `(# | b #)`, `(# a | b | c #)`) in
  expressions, patterns and types, read as nested `Either`, as unboxed
  tuples are read as tuples; `tagToEnum#`.
- `Data.Bifoldable` (base's class, defaults and folds, with `Either` and
  pair instances); deepseq's `NFData1`/`NFData2` (`liftRnf`, `liftRnf2`,
  `rnf1`, `rnf2`); `Show2`'s `liftShowList2`; `Data.Semigroup`'s
  `stimesIdempotent` and `stimesIdempotentMonoid`; `Data.Data`'s `gcast1`
  and `gcast2`, which always answer `Nothing` (no `Typeable` evidence to
  compare with).
- `Data.Bifunctor` is base's class (`bimap`, `first`, `second`, with pair,
  triple and `Either` instances and user instances); `bimap` had no
  implementation. `Data.Foldable.fold` (at any Monoid; it had none either),
  `Num` for `Sum` and `Product`, `fork#`/`forkOn#` and GHC.Conc's `ThreadId`
  constructor, `GHC.IO.unsafeUnmask`, `BlockedIndefinitelyOnMVar`/`OnSTM`,
  `asyncExceptionToException`/`FromException`. With them every module of
  `async`'s library compiles (hx then fails linking its benchmark programs:
  bhc does not link object files yet).
- `bhc A.o Main.o -o prog` links object files `-c` compiled, with the
  bundled library package's objects and each visible registered package's
  archive (`library-dirs`/`hs-libraries` of its `.conf`, scoped by
  `--package-id`): hx's link step. bhc read every input as source, so no
  hx-built executable could link. (A package's C sources and `capi` imports
  are not compiled yet.)
- `foreign import capi` reaches what only C can: a `static inline`
  function, a macro or (`value`) a constant from the declared header. As in
  GHC, each import calls a generated wrapper; bhc writes them per module
  (`Module.capi.c`, compiled beside the module's object with the package's
  header directories) for `-c` and whole-program builds alike. hashable's
  xxHash imports link, and an hx-built program using unordered-containers
  and hashable runs.
- `Control.Concurrent.yield`, and `Control.Exception`'s `MaskingState`
  (`Unmasked`, `MaskedInterruptible`, `MaskedUninterruptible`) with
  `getMaskingState` at that type: the states match, compare and show
  (`print =<< getMaskingState` showed an address).
- `System.IO.fixIO`, for an action that does not use its own result: bhc
  cannot pass a value on unevaluated, so one that does fails with an error.

### Changed

- `Fractional`, `Real` and `Integral` dictionaries are on by default under
  the closure IO model, as `Num`'s are (spec/BHC-BRIEF-0011).
  `BHC_FRAC_DICTS=0` and `BHC_INT_DICTS=0` turn them off.
- A `Num a =>` function takes `a`'s `Num` dictionary, as in GHC, under the
  closure IO model (spec/BHC-BRIEF-0011): arithmetic at a type variable
  uses the caller's number type, also for user `Num` instances and
  newtype-derived ones. `BHC_NUM_DICTS=0` turns it off.
- `showList` is `[a] -> ShowS`, as in base (it gave a `String`).

### Fixed

- A program's own exception shown through `SomeException` printed
  `<<exception>>`: `catch … (\(e :: SomeException) -> … show e)` and
  `print (toException (Bang 5))` now show the value (`Boom`, `Bang 5`), as
  GHC does, and so does the message of an uncaught one.
- A text encoding's name carried its failure mode: `show` of the file-system
  encoding was `UTF-8//ROUNDTRIP` and of `mkTextEncoding "UTF-16BE//IGNORE"`
  `UTF-16BE//IGNORE`. As in GHC 9.8 they are `UTF-8` and `UTF-16BE`, and
  `utf16le` is `UTF16-LE`.
- A function without a signature lost its numeric constraint: `k x y = 1`
  was typed `a -> b -> c` rather than `Num c => a -> b -> c`, so `k () ()
  + 0.5` printed `0.5`, `k () () :: Integer` crashed, and `putStrLn (k 1
  2)` was accepted. A use of a function with a `Num`, `Fractional`, `Real`
  or `Integral` constraint now asks for it at the use site, where it is
  defaulted (`print (k True ())`) or rejected (`No instance for Num
  [Char]`), and a binding with no arguments (`let v = k () ()`) is not
  generalized over a numeric variable (the monomorphism restriction).
- A user `Integral` or `Real` instance's methods were not used at its type:
  `toInteger (M 7)`, `` M 47 `div` M 10 ``, `fromIntegral (M 42) :: Double`
  and `even (M 4)` ran the builtins on the constructor (`toInteger (M 7)`
  crashed; a newtype over `Int` only worked because it is erased). They now call the
  instance (its method bodies are type-checked, so `toInteger a` inside
  converts the `Int`), with `Integral`'s class defaults for the methods it
  leaves out, and `realToFrac`, `even`, `odd`, `gcd` and `lcm` go through
  its `toInteger`/`toRational`.
- `sum`, `product` and `fromIntegral` at a type variable with a `Num`
  dictionary went through the builtins, which add and convert machine
  numbers, not the dictionary's methods. They now use the dictionary
  (`fromIntegral` from a concrete integral type), so `total :: Num a => [a]
  -> a; total xs = sum xs + fromIntegral (length xs)` gives GHC's result at
  a user `Num` type.
- The playground's evaluator knew tuples only up to five elements and none
  of the operations a builtin `Eq` or `Ord` dictionary calls, so a program
  passing one (a local `factorial n = if n <= 1 then 1 else …`) failed with
  `unbound variable`. Tuples now go up to 15, as in GHC, and the dictionary
  operations compare as the evaluator's own `==` and `compare` do.
- With `BHC_NUM_DICTS=1`, a local function without a signature that does
  arithmetic on its argument (`where twice y = y + y`) used the enclosing
  function's `Num` dictionary at every type: inside `both :: Num a => a ->
  (a, Int)`, `twice 3` crashed. As in GHC it is now generalized over its
  `Num` (and `Eq`, `Ord`, `Show`) constraints and each use passes its own
  type's dictionary, and a literal argument (`sumP = go 0`) no longer fixes
  the enclosing signature's type variable at `Int`. A binding written
  without arguments (`f = (,10)`) stays monomorphic, as the monomorphism
  restriction says, and so does one that uses such a function (`total =
  count xs + 0`). A local matching a literal (`isZ 0 = True`), or calling
  a function with class constraints of its own (`n <- safeRead w`, which
  needs `Read`), is compiled as before.
- A local helper with its own class constraint (`where sh :: Show b => b ->
  String`) used the enclosing function's dictionary instead of its own:
  inside `f :: Show a => a -> …`, `sh True` printed a number. It now takes
  its own dictionaries, like a top-level function, including in its
  recursive calls.
- `x ^ n` at a type the program gives its own `Num` instance (`V2 2 3 ^ 4`,
  a polynomial type) multiplied two constructors' addresses and crashed. It
  is now GHC's repeated squaring over the instance's `*` (closure IO model).
- `x ^ n` at `Double` and `Float` multiplied in a different order from GHC
  and rounded differently: `1.1 ^ 5` was `1.6105100000000008`, not
  `1.6105100000000006`. It now multiplies as GHC does, at `Float` in single
  precision.
- `fromInteger` had no argument type: `fromInteger True` was accepted, and
  in `fromInteger 7 :: Double` the literal was a machine `Int` whose bits were
  read as the double (`3.5e-323`); `fromInteger 7 :: Integer` crashed.
- A `Num` instance without `-` or `negate` takes the class defaults, `x - y
  = x + negate y` and `negate x = fromInteger 0 - x`, in its dictionary,
  where the slot held an error.
- A recursive call passed to an unknown function at `Int`, `Double` or
  another machine number (`x * g x (n - 1)` in a specialized copy) was passed
  as a thunk, which a machine number cannot be; the callee read the thunk's
  address as the number.
- A local function matching a numeric literal (`let isZ 0 = True; isZ _ =
  False`, `go 0 acc = acc; go n acc = …`) never matched it when used at
  `Integer` or `Double`: `isZ (0 :: Integer)` was `False`, and a recursive
  one overflowed the stack. Its copy at that type now compares the literal
  at the type, types the argument it recurses on, and is also made when the
  result type is left to defaulting.
- `concat`, `and` and `or` at a `Foldable` other than a list (a derived
  instance, `Maybe`, `Either`) were type errors; they now consume the
  container's elements, as `sum` and `length` do.
- The value in `Right v` of a `try` whose exception type is given only by
  a pattern (`Left (e :: SomeException)`) had no type, and `print v`
  printed an address. `try` applied to an IO action now has
  `Control.Exception`'s type there.
- `realToFrac` from a `Float` gave the double the value was held as:
  `realToFrac (0.1 :: Float) :: Double` was `0.1`, not
  `0.10000000149011612`.
- `forever` at `Maybe`, `Either` or a list: `forever Nothing` was `Just ()`
  under the closure IO model and never returned under the eager one. It
  now stops at `Nothing`, `Left e` or `[]`, as in GHC.
- `floor`, `ceiling`, `round`, `truncate` and `properFraction` of a
  `Rational` read the ratio's pointer as a Double: `truncate (10 / 3 ::
  Rational)` was `0`. They are now exact.
- `(==)`, `(/=)`, `(<)`, `(<=)`, `(>)` and `(>=)` passed as a function at a
  string, list, `Maybe`, tuple or `Integer` compared addresses:
  `groupBy (==) ["a", "a"]` grouped nothing and `zipWith (==)` on strings
  answered `False`.
- `ArithException`'s constructors (`DivideByZero`, `Overflow`, …) were not
  in scope as patterns, so `Left DivideByZero -> …` on a caught exception
  did not compile.
- A function that throws, its result read by a builtin (`fst`, `snd`,
  `maybe`, `length`, `show`), segfaulted inside `try (evaluate ..)` instead
  of being caught: a call's null result with an exception pending now
  returns from the caller, and a builtin's argument is no longer lowered as
  a tail call.
- `void` had no type in the checker, so `void (Just 3)` inside `main` was
  built at IO and printed an address.
- `isLeft`, `isRight`, `isOctDigit`, `scanl`, `scanr`, `scanl1`, `scanr1`
  and `unfoldr` had no type in the checker: `map isRight` printed `0`/`1`,
  and a `scanl` or `unfoldr` producing strings printed addresses.
- `Data.Map`'s `m ! k` crashed on every use: the map and key reached the
  lookup in the wrong places. A missing key now raises GHC's error, which
  `try` catches. `Data.IntMap`'s `!` was unbound and now works.
- A local value whose type holds an unannotated literal's type (`let m =
  M.fromList [(1, "a")]`) was generalized over it, so `print (M.toList m)`
  printed the strings as addresses. The monomorphism restriction now keeps
  that type, under both IO models.
- A `Show` instance that defines only `show` was parenthesized inside
  another value: `print (Just (C 4))` gave `Just (C 4)`, where base's default
  `showsPrec` gives `Just C 4`. An instance defining `showsPrec` keeps its own
  parentheses.
- `Data.Map.foldMapWithKey` was a stub, so a program using it did not
  compile.
- `print` of a list built by a lambda applied in place, whose element type
  is left to defaulting, printed the list's address.
- `Data.Text.dropWhileEnd`, `takeWhileEnd` and `dropAround` on an
  OverloadedStrings literal printed an address: the literal was left
  unpacked because the functions had no type.
- Under the eager IO model, a hand-written `foldMap` (`foldMap f (Two a b) =
  f a <> f b`) failed to compile with "`<>` is not implemented": the method
  took no `Monoid` dictionary, though its callers passed one. It now takes it
  under both IO models, and a recursive `foldMap (foldMap f) rs` calls the
  instance's own method.
- A user `Traversable` instance whose `traverse` recurses through a list
  (`Rose <$> f a <*> traverse (traverse f) rs`) used the list traversal
  without the applicative's dictionary, so `traverse Just (Rose 1 [])` gave
  `Nothing`. Closure IO model.
- A `State` computation started from an unannotated `[]`
  (`execState (modify (++ [1])) []`): the list's element type was not
  inferred through `MonadState`'s functional dependency, `modify` got no
  dictionary, and the program crashed. Closure IO model.
- `join` at any monad once `Control.Monad` is imported: the import's `join`
  was untyped, and `print (join [[1],[2,3]])` printed an address. The
  builtin `join` was typed at lists only, so `join (Just (Just x))` was
  rejected without the import.
- A hand-written `showsPrec` of `instance Show a => Show (T a)` under
  `ScopedTypeVariables`: `showsPrec 11 x` at the instance's `a` showed
  anything but an `Int` as an address (`print (Wrap "s")`).
- A user `Num`/`Fractional` instance with a numeric context
  (`instance Num a => Num (V a)`) is used: `V 1 2 + V 3 4` reached the
  builtin `+` and crashed, and so did `Data.Complex` arithmetic. Closure IO
  model only.
- `fromInteger` in a `Num`-polymorphic body used at `Int` returned the
  `Integer`'s address (`conv n = fromInteger n + 1`).
- `state` from `Control.Monad.State` under the eager IO model, which had
  typed it but generated no code for it.
- The function instances of `Functor`, `Applicative` and `Monad`:
  `zip <*> tail` printed nothing, `(+) <$> (*2) <*> (+10)` added the wrong
  things, and a `do` block over functions crashed.
- Floating-point ranges (`[1.0, 1.5 .. 3.0]`, `[0.5 ..]`, `[1, 1.25 .. 2 ::
  Float]`) failed with "expected integer value"; they now count as base does,
  overshooting `[1.5 .. 3.0]` by up to half a step.
- `subtract` at `Double` and `Integer` failed to type-check, and `subtract` and
  `fromJust` warned that they were stubs.
- `minBound`/`maxBound` at a tuple type segfaulted.
- `maximumBy` returned the first of several equal maxima; base returns the
  last.
- No stub warnings for `Data.Set`, `Data.Map` and `Data.IntMap` functions bhc
  implements, such as `S.elemAt`, `M.splitLookup` and `IM.fromListWith`.
- `numerator`/`denominator` are typed `Integer` and return a boxed
  `Integer`, so `Integer` arithmetic on them works and a tuple holding
  one no longer prints a `fromRational … :: Double` beside it as raw
  bits.
- A pattern on base's `ErrorCall msg` binds the message (it was a stub
  constructor that never matched), and `handle` honours its handler's
  exception type like `catch` (an `ErrorCall` handler under `handle`
  caught `IOException`s too).
- An instance method defined as another method of its class at the
  instance context's type (`instance Pretty a => Pretty [a] where pretty =
  prettyList`, the `showList` pattern) takes that method from the context's
  dictionary; it was taken at the instance itself and crashed.
- `printf "%s"` of an argument typed `String` (`("ok" :: String)` under
  `OverloadedStrings`) prints the characters, not `"ok"` with quotes; a
  `Text` argument formats as its characters.
- `readHex`/`readOct`/`readDec` at `Integer` (bignums included); at `Int`
  they no longer warn that a stub is used.
- `import System.IO` under the closure IO model no longer prints hundreds of
  "stub function used" warnings from bhc's own bundled library modules.
- `nub`, `group`, `delete`, `union`, `intersect`, `elem`, `notElem` and
  `elemIndex` at an `Eq a =>` element compare through the `Eq` dictionary (or
  one reaching it, such as `Ord a =>`); `elemIndex` at a derived-`Eq` type
  too. They compared addresses: `nub` kept duplicate constructors and `elem`
  was `False`. Closure IO model only.
- `readMaybe`/`reads` at `Float`.
- `maximum`, `minimum` and `sort` at an `Ord a =>` element type (and in a
  class default under an `Ord` superclass) compare through the `Ord`
  dictionary; they compared raw words, so `big = maximum` over a derived-`Ord`
  enumeration returned its first constructor. Closure IO model only.
- A class's default method that uses a builtin superclass at the class's
  type (`class Show a => C a where render = show`, `same x y = x == y` under
  `Eq a`) takes the method from the instance's superclass dictionary; it
  printed addresses for instances that kept the default.
- Local values that refer to each other (`where xs = 1 : ys; ys = 2 : xs`,
  or two parsers joined by `<|>`) build their knot; each was lifted as a
  producer calling the other's, and the program overflowed its stack or
  crashed.
- An `Alternative` instance that defines only `empty` and `<|>` gets base's
  `many`, `some` and `optional`; they did not compile. `<|>`, `many` and
  `some` imported from `Control.Applicative` keep their types, so a
  hand-written parser's results print as values instead of numbers.
- `Numeric.showEFloat` and `showGFloat`, and `printf`'s `%e` and `%g`, format
  as GHC does (`1.2345e3`, `1.0e-4`); they did not compile.
- `readMaybe` and `reads` at `Double` parse a `Double`; they parsed an `Int`
  (`readMaybe "3.5" :: Maybe Double` was `Nothing`, `"3"` gave `1.5e-323`).
- `realToFrac` of a `Rational` is its quotient (it read the pair's pointer as
  a `Double`), and `toRational`'s result is a `Rational`, so a tuple holding
  one shows its other components correctly.
- `fromLeft`/`fromRight` imported from `Data.Either` keep their types:
  `fromRight 'z' e` printed `122`.
- `max`, `min`, `compare`, `maximum` and `minimum` over comparison results
  (`max (x == y) False`, `maximum [a < b, c]`) order them as `Bool`s; they
  dereferenced the raw result and crashed.
- `Data.Set.notMember` answers the negation of `member`; it answered as
  `member` did (`S.notMember 3 (S.fromList [3])` was `True`).
- `Data.Set`'s `split`, `splitMember`, `minView`, `maxView`, `elemAt`,
  `findIndex`, `lookupIndex`, `take`, `drop`, `splitAt`, `deleteAt`,
  `lookupLT`/`lookupGT`/`lookupLE`/`lookupGE`, `disjoint`,
  `cartesianProduct`, `mapMonotonic` and the `*Antitone` functions compile
  and run; they were not in scope.
- `Data.Map`'s `split`, `splitLookup`, `insertWithKey`, `insertLookupWithKey`,
  `adjustWithKey`, `updateLookupWithKey`, `mapKeysWith`, `mapAccum`,
  `mapAccumWithKey`, `lookupIndex`, `findIndex`, `take`, `drop`, `splitAt`,
  `deleteAt`, `fromSet`, `fromListWithKey`, `partitionWithKey`, `mapEither`,
  `spanAntitone`, `takeWhileAntitone` and `dropWhileAntitone` compile and
  run; `differenceWith`, `keysSet` and `mapMaybeWithKey` print their results
  (they printed addresses).
- `Data.IntMap`'s `fromListWith`, `alter`, `foldrWithKey`, `unions`,
  `notMember`, `findMin`/`findMax`, `deleteMin`/`deleteMax`, `partition`,
  `insertWithKey`, `lookupMin`/`lookupMax`, `lookupLT` and the other
  neighbour lookups, `splitLookup`, `minViewWithKey` and the rest of the
  `Data.Map` API above work at `IntMap`; they were not in scope or did not
  compile.
- `Data.Text.compareLength` is `Text -> Int -> Ordering`; it was typed as
  `length`, so no use of it type-checked.
- A `Semigroup s =>` or `Monoid m =>` function used at `Maybe t` combines
  two `Just`s with the element's `<>`; it aborted, or crashed reading a
  `Monoid (Maybe a)` dictionary that did not exist.
- `import M hiding (T(..))` hides `T`'s field selectors as well:
  `import Data.Monoid hiding (First(..))` next to `Data.Semigroup` left
  `Data.Monoid`'s `getFirst` in scope and the program did not type-check.
- `Data.Text`'s `justifyLeft`, `justifyRight`, `center`, `transpose`,
  `foldl`, `foldr`, `scanl`, `mapAccumL`, `unfoldr`, `splitAt`, `breakOn`,
  `breakOnEnd`, `breakOnAll`, `inits`, `tails`, `chunksOf`,
  `commonPrefixes`, `elem`, `find`, `findIndex`, `partition`, `index`,
  `maximum`, `minimum`, `zip` and `zipWith` compile and run; they were
  unimplemented or not in scope.
- `traverse_`/`for_` tie the container's elements to the function:
  `traverse_ print "ab"` printed the characters as numbers. Over a list they
  run as `mapM_`, which also stops `for_ (zip [1 ..] xs) f` dropping elements
  under the eager IO model.
- `foldr f z` with its container still to come (`toList' = foldr (:) []`) at
  a user `Foldable` folds through the instance; it walked the container as a
  list and crashed.
- `<>`, `mappend`, `mconcat` and `mempty` at `Maybe t` (`Just [1] <> Just
  [2]`, `Just (Sum 1) <> Just (Sum 2)`, `mconcat [Just "a", Nothing]`) combine
  two `Just`s with the element's own `<>`; the program aborted with
  "Semigroup (Maybe a): <> of two Justs needs the element's instance", and
  `mconcat` and `mempty` did not compile.
- A point-free `traverse f`, `mapM f` or `sequenceA` at a hand-written
  `Traversable` (`number = traverse f`) calls the instance's `traverse`; it
  walked the tree as a list and crashed.
- `Foldable` functions used as values at a user container (`fmap toList m`,
  `map sum trees`, `map (any even) trees`) fold the container; they printed
  addresses or crashed. `map toList xss` keeps its element type, and a
  `foldMap` written as `f a <> foldMap (foldMap f) rs` folds every subtree.
- `<>` combines functions that return `Ordering`, so
  `sortBy (comparing age <> comparing name)` sorts by age, then name. Under the
  eager IO model, `<>` at `Ordering` no longer stops compilation.
- A local recursive group of one value and functions that refer back to it
  (`where a = map f xs; f _ = … a …`) handed out a producer of the value
  instead of the value: `consts 2` printed an address.

- A hand-written `showsPrec` never received the precedence it was called at:
  `showsPrec 7 (A (N 1) (N 2)) ""` and `print (M (A …) …)` printed `1 + 2 *
  3` without the parentheses `showParen (p > 6)` asks for. The instance's own
  method is now called.

- A local binding named like a builtin was compiled as the builtin:
  `caesar n = map shift where shift c = …` used `Data.Bits.shift` and
  printed an empty string; `where rotate x = …` used `rotate`.

- `||` and `&&` evaluated their right operand even when the left one
  decided: `True || undefined` failed and `f n = n == 0 || f (n - 1)` never
  stopped. They now short-circuit.
- `and`/`or` over comparison results (`and [1 == 1]`, `or (map even xs)`)
  printed nothing: the elements were read as `Bool` constructors.
- `printf` accepts `%o` and `%X`.

- A backtick operator always parsed at `infixl 9`: `10 ^ 20 \`mod\` 7` was
  `10 ^ (20 \`mod\` 7)` and `(==) \`on\` map toLower` applied `on` to `map`.
  Backtick operators now take base's fixities (`div`, `mod`, `quot`, `rem`
  `infixl 7`; the shifts `infixl 8`; `xor` `infixl 6`; `seq` `infixr 0`; `on`
  `infixl 0`) and the module's own `infixl`/`infixr` declarations.
- `Just 5 <* Just 2` (and `<*` in `Either`) crashed, run as an IO action.

- A class default method that returns through the class's `Monad`
  superclass (`stx f = getx >>= \s -> … putx s' >> return a` in `class
  Monad m => MS s m`, and so mtl's `state` in a `do` block) compiled
  `return` with no monad and crashed.

- `state` from `Control.Monad.State` did nothing: `runState (state f) 5`
  printed nothing and `mapM (\x -> state …)` crashed. An imported class
  method under its module-qualified name was not recognised as a method, so
  the class's default was called instead of the instance's own `state`.

- `filterM`, `foldM`, `zipWithM`, `zipWithM_` and `replicateM_` outside IO:
  `filterM (const [True, False]) xs` (the powerset) and `filterM` in `Maybe`
  or `Either` segfaulted, `foldM` in the list monad printed an address,
  `zipWithM` there crashed, and after `import Control.Monad`
  `replicateM_ 2 [1, 2]` ran as IO and printed nothing. They now run through
  the monad's own `>>=`, and their types name any monad.

- `sortBy (comparing (Down . snd))` sorted ascending: with a key that is not
  a bare constructor, `comparing` compared the keys as machine integers
  instead of through the key type's `Ord` (`Down`'s, or a user type's).
- `print (showParen True (shows 4) "")` printed an address, and
  `print (showString "x" (shows 4 ""))` a list of numbers: `showParen`,
  `showString` and `showChar` had no type, so the result was not known to
  be a `String`.
- A `Num` or `Fractional` instance on a data type was not used: `V 1 2 +
  V 3 4` ran the builtin `+` on the two constructors and crashed (a newtype
  only worked because it is erased). Its methods are now called, literals at
  the type go through its `fromInteger`/`fromRational`, `-` and `recip`
  default as in the class, and `sum`/`product` fold with it. The instance's
  own bodies are now type-checked, so `negate`/`fromInteger` on a `Double`
  field there no longer work on the number's bits.
- `>>` and `*>` at the list monad: a `guard` (or any unbound statement) in a
  list `do` block crashed under the closure IO model and was ignored under
  the eager one.
- A self-referential list bound by `let`/`where`, `fibs = 0 : 1 : zipWith
  (+) fibs (tail fibs)`, failed with `<<loop>>` (a top-level one worked).
- `toRational` printed an address, read a `Double`'s bits as an integer and
  an `Integer`'s pointer as its value; `fromRational` to `Double` was the
  identity. A `Double` now converts to its exact fraction (as far as bhc's
  64-bit `Rational` holds it).
- `Foldable` functions over a `Data.Map`, `Data.IntMap` or `Data.Set`
  (`sum`, `length`, `maximum`, `elem`, `mapM_`, `forM_`, `foldr`, `toList`,
  …) and `fmap` over a `Map` walked the tree as a list: they crashed, or
  `length` counted the tree's words.
- `Data.Map.toDescList` and `Data.Set.toDescList` were ascending.
- `toEnum` ignored the type it was used at: in a module deriving `Enum` for
  one type, `toEnum 66 :: Char` and `map toEnum codes :: String` called that
  type's `toEnum` and failed with "bad argument".
- A generated record-field selector of a type with several constructors
  drew a non-exhaustive pattern warning; GHC gives none by default.
- `Data.Text.unsnoc` printed addresses (it was implemented in code
  generation but reached it as a stub); `Data.ByteString.Char8.uncons` did
  not compile, and `Data.ByteString.uncons`/`unsnoc` and
  `Data.ByteString.Char8.unsnoc` were not in scope.
- WASM: a recursive local function (`where`/`let`) trapped with an indirect
  call type mismatch: its closure captured its own binder before the binder
  held it. The closures of a recursive group are now patched once they all
  exist. A multi-clause local function's fall-through to its next clause is
  evaluated only when taken (`go 0 acc = acc; go n acc = go (n - 1) …`
  recursed without end). `init` and `last` are implemented, and
  `take n (iterate' f x)` is unrolled like `iterate`.
- `Data.List`'s `permutations` (in GHC's order), `singleton`, `unsnoc`,
  `zipWith4` and `iterate'` compile; `permutations` type-checked but had
  no code generation, the others were not in scope. A qualified use of the
  `Data.List` functions bhc defines over the list builtins (`L.zip4`) no
  longer warns that it is a stub.
- A list comprehension's guard and generator variable are typed by the
  checker: the `[]` of a guard shared the guard expression's span and the
  generator's lambda the outer `concatMap`'s, so under the eager IO model
  `[x | x <- ws, x > 10]` over `[Word64]` compared signed.

- `Word` and `Word64` are unsigned: `maxBound` is 18446744073709551615 and
  `minBound` 0; comparisons, `compare`, `min`/`max`, `div`/`mod`/`quot`/`rem`,
  `sort`/`maximum`/`minimum`, `Map`/`Set` keys and derived `Ord` order them
  unsigned; `show` (also inside lists, tuples, `Maybe` and records),
  `toInteger` and conversion to `Double` read the full word. They were signed
  throughout, so `maxBound :: Word64` printed 9223372036854775807 and a
  wrapped subtraction printed a negative number. Sections and lambdas over
  `[Word64]`, and polymorphic `Integral` functions used at `Word64`, take the
  unsigned operations too.
- Under `--target=wasi`, `print` of a computed `String` (`takeWhile p s`)
  showed only its first character.

- `insertBy`, `deleteFirstsBy`, `dropWhileEnd`, `findIndices`,
  `elemIndices`, `isSubsequenceOf`, `uncons`, `subsequences` and `zip4`
  from `Data.List` were stubs, so a program using one did not compile; they
  are now implemented, and partial applications such as
  `foldr (insertBy cmp) []` work.
- A `case` on a string literal with constructor alternatives
  (`case "abc" of (c:_) -> …; _ -> …`) took the default alternative.
- `foldr`, `minimum`, `maximum`, `length`, `maximumBy`, `minimumBy` and the
  other `Foldable` functions over `Maybe` and `Either` crashed (the
  container was walked as a list); they now fold its zero or one element.
  `find`, `foldr1` and `foldl1` take any `Foldable`, and `toList` of an
  empty `Maybe Char`/`Either e Char` shows as `""`.
- `compare`, `min`, `max`, `gcd`, `lcm`, `divMod` and `quotRem` of
  `Integer`s bound by a lambda or a comprehension's generators
  (`[compare x y | x <- xs, y <- xs]`) compared the bignums' addresses or
  crashed; `foldr min 0 xs` over `[Integer]` likewise. They now take the
  type from the operator when the operands do not carry it.
- `showsPrec d` of a derived infix constructor left out parentheses when
  the text began with one (`showsPrec 11 ((-1) :+: Z)`) and ignored the
  constructor's fixity (`showsPrec 6` of an `infixr 5` value); it now
  parenthesizes as base does.
- `M.fromListWith` merged every `Set` key into one, comparing the sets by
  their elements' type, and `()` keys built by `zip` stayed apart; both
  now compare by content, as with `M.fromList`.
- Sized integers (`Int8` … `Int32`, `Word8` … `Word32`) wrap at their
  width as in GHC. `(250 :: Word8) + 7` gave 257, `fromIntegral (-3 ::
  Int) :: Word8` gave -3 and `sum`, `product`, `lcm` and polymorphic `Num`
  functions at `Word8` overflowed; the constant folder, builtins, primitive
  operations and calls now reduce a result to its type's range.
- `fromIntegral` of an `Integer` beyond 64 bits to `Double` gave `0.0`; it
  now rounds the whole bignum (`2^70` is `1.1805916207174113e21`), and to
  `Int` it keeps the low 64 bits.
- An annotation on one element of a list literal (`[Nothing :: Maybe Int]`,
  `[7, 250 :: Word8]`) now types the whole list, so `isPrefixOf [Nothing]
  [Nothing :: Maybe Int]` is `True`.
- `maximumBy` and `minimumBy` imported by name (`import Data.List
  (maximumBy)`) had no type, so `print (maximumBy cmp xs)` printed an
  address and `not (maximumBy compare [1 :: Int])` type-checked. They take
  the builtin's scheme, now `Foldable t => (a -> a -> Ordering) -> t a -> a`;
  `foldl1` and `foldr1` lose a `forall a. a` placeholder the same way.
- `sortOn` by a key mentioning the element (`sortOn (\x -> (x, x))`) over
  lists, `Maybe`s or `Integer`s compared the key's parts as words, and
  `isPrefixOf [Nothing] ms` (the first list unannotated) compared `Maybe`s
  that way: the call's type kept a variable its arguments resolve.
- A list literal under a type annotation (`([Just 1, Nothing] :: [Maybe
  Int])`) had no type in Core, so the functions above compared its elements
  as words; the annotation's element type now types its spine.
- `isPrefixOf`, `isSuffixOf`, `isInfixOf` and `stripPrefix` over lists, tuples,
  `Maybe` or user types compared elements as words (RTS `bhc_list_*_by`), and
  `show` of a `maximumBy`/`minimumBy`/`head`/`last` call inside a tuple printed
  an address.
- Map keys and set elements of types a machine word does not order (`Integer`,
  `Bool`, tuples, lists, `Maybe`, user types) were ordered by address: equal
  keys did not meet, lookups missed and `toList` came out in allocation order.
  They compare through the type's descriptor (key kind 5,
  `bhc_container_key_comparator`). `insert` on an equal key keeps the new key,
  as base does. Checked against GHC 9.8.4: 460 more expressions agree.
- Maps and sets as keys, or inside `Maybe` and lists, compared by address in
  the RTS's descriptor comparison; they compare by their ascending lists.
- A derived `Show` of an infix constructor printed it prefix (`:+: 1 Z`); it is
  `1 :+: Z`, with operands parenthesized by the constructor's fixity as base
  does. `lookup` at `Bool` and `Integer` keys compared words and missed. A
  field or `Just` payload is parenthesized by a space at its top level, so
  `Just ((-1) :+: Z)` keeps its parentheses.
- A derived `Eq` or `Ord` of a parameterized newtype (`newtype WP a = WP (a,
  Int)`) compared its field by address: `WP ('a', 1) == WP ('a', 1)` was False.
  It is derived as for the one-constructor data type. Checked against GHC
  9.8.4: 71 more expressions agree.
- `compare`, `<`, `max`, `sort` and the like on maps and sets compared their
  addresses. They compare the ascending `(key, value)` and element lists, as
  base does (RTS `bhc_map_compare`, `bhc_set_compare`). Checked against GHC
  9.8.4: 106 more ordering expressions agree.
- `max`, `min`, `sort`, `maximum` and `minimum` at a parameterized user type
  (`P Integer Char`, `Tree Int`), alone or inside a tuple or `Maybe`, compared
  addresses; and `compare x y` over values whose type only the operands give
  (a list comprehension's) answered LT. Checked against GHC 9.8.4: 41 more
  ordering expressions agree.
- `nub`, `elem`, `lookup`, `group` and the like over lists, tuples, `Maybe`,
  maps or sets compared elements by address; maps and sets inside other types,
  a map's structured values, and `Ordering` and `Bool` values from a list
  comprehension likewise. Checked against GHC 9.8.4: 282 more expressions agree.
- `==` inside a container: `[Red] == [Red]`, `(1, Red) == (1, Red)`, `Just Red ==
  Just Red` and the same at `Either`, and lists of `Bool`, compared addresses and
  were False. Elements now compare by their own instance.
- A derived instance of a type with a field written as a type synonym showed an
  address and compared False.
- Types of one name declared by two modules of a whole-program build (or a
  multi-file `check`) are two types: the checker accepted one for the other, and
  `show` and `==` ran the other type's code. Not yet under `-c`
  (BHC-BRIEF-0012).
- `fromIntegral`, `toInteger` and `realToFrac` at a type variable, within a
  module: `f :: Integral i => i -> Int; f n = fromIntegral n` returned a
  heap address at `Integer`, its `Double` counterpart read the integer's
  bits as a double, and `toInteger` crashed at `Int`.
- A local function polymorphic in several numeric types (`go :: (Integral a,
  Num b) => a -> b`) used at two of them in one function answered addresses
  and garbage doubles.
- A self-recursive local function used at a numeric type other than `Int`, or
  at several (`pw b k = if k == 0 then 1 else b * pw b (k - 1)` at `Integer`),
  crashed or answered addresses.
- The same for functions imported from a library: a module's `.bhc` body file
  now carries the checker's types of its class-polymorphic functions, and an
  imported function of several type variables is copied at numeric types.
- Derived instances of a type from a module compiled with `-c`: `show` printed
  the payload, an address or a blank line, `==` compared addresses, and an
  enumeration crashed. Interfaces now list the derived methods (used where one
  module only has a type of that name).
- `max`/`min` of a literal and a value of a newtype with a derived `Ord` did not
  compile where the `compare` was imported.
- A `let` in a guard (`| let y = f x = …`, `| let m = n * 2, m > 10 = …`,
  also over several lines and in case alternatives) did not parse.
- With ScopedTypeVariables an instance head's variables scope over its
  methods: `sumSize :: Tagged a` in hashable's generic instances meant the
  method signature's `a`, and code generation failed.
- A multi-parameter class's method used at one of several same-class
  dictionaries (`instance (GSum arity a, GSum arity b) => …`) could take the
  wrong one and crash.
- A function argument pattern could not start with `(#`.
- Through a package database, the names an exposed module re-exports from
  one of its package's hidden modules (`Data.Hashable`'s `Hashable (..)`,
  from `Data.Hashable.Class`) were not found, nor were the hidden modules'
  instances.
- A local function's later parameters took the first one's type (`let sc d
  x = showsPrec d x` showed a `Char` as its code), and a type signature in
  a `do` block's `let` was ignored.
- Codegen's raw address conversions go through named boundary helpers; the
  boundary lint failed since the foreign-memory primitives.
- A bodiless `#define X` expanded to `1` in code; it expands to nothing, as
  in cpp (async's `CALLSTACK`), and `#if X` stays true.
- An imported constructor replaces one of bhc's placeholders for external
  packages of the same name (X11's `Full`, unordered-containers' `HashMap`).
- Under `-c`, an imported class-body default named like a builtin (`first`)
  called the builtin.
- A class's default method body was type-checked without its method's
  signature, so its arguments' types were never pinned: a superclass method
  called on one (`fill _ b x = put1 b x` under `class Sink Box a => Holder h
  a`) found no instance and failed code generation, and an ill-typed
  default was accepted. Defaults are now checked at their declared type
  (#189, vector's `basicUnsafeCopy`).
- `sconcat` and `stimes` were not in scope as values, so an instance that
  defines `stimes` through the inner type's (`stimes n (Tagged a) = Tagged
  (stimes n a)`) did not compile. An instance's own `stimes` is now called
  with its context's dictionaries, and a type without one gets base's
  default through its `<>`.
- A `Bits` method at a type with its own `Bits` instance ran the machine
  word operation on its representation, or failed code generation; it calls
  the instance's definition.
- `Proxy`, imported through `Data.Data` or `Data.Typeable`, was a stub.
- A constructor with an existential type variable, imported through an
  interface (`data Stream m a = forall s. Stream (s -> m (Step s a)) s`),
  had one state type for the whole importing module, so two streams over
  different states could not both be built (vector's `concatVectors`,
  `enumFromTo_small`); and its bare `s` field did not share the stepper's
  `s`.
- `fromException` was `Just` at every type, so the first of `catches`'
  handlers took any exception. It is `Just` only when a handler for the
  type would catch it, also through an `Exception` dictionary (an
  existential `Handler`'s), which now carries the type's tag.
- An existential constructor imported from another module (an interface
  or the same build) was built without its dictionaries; and a lambda
  matching one in a parameter (`\(Handler h) rest -> …`) did not have them
  in scope in its body.
- A synonym for an imported type of its own name (`type Bundle = M.Bundle
  Id`) expanded into itself until the compiler ran out of stack; and a
  qualified `M.Bundle` beside it, meaning the imported type, was expanded
  as the synonym, in the module and in its interface.
- An existential constructor whose variable sits inside a field's type
  (`forall e. C e => Handler (e -> String) e`) was built without its
  dictionary, the dictionary being sought for the whole field's type; and
  matched in a function's arguments, its fields were bound from the
  dictionary's slot on.
- A class method with type variables of its own (`fromGFinite :: f a ->
  Integer`) was checked bare in an instance, so a literal in it defaulted
  to `Int` before meeting the class's type (random).
- bytestring's `PS` constructor and pattern (pointer, offset, length).
- An associated type instance with a parenthesized head (`type (Item T) =
  Char`, text-short) or written `type instance` did not parse.
- `Control.Monad`'s `ap` was typed at lists only, so `(<*>) = Monad.ap`
  (qualified) did not check; at the list monad it built a wrong value.
- `mconcat` at a type variable did not use the `Monoid` dictionary in scope.
- An unqualified import of a container module's own function named like a
  Prelude one (`import Data.ByteString.Short.Internal (length)` with the
  Prelude's hidden) took the Prelude's `Foldable` function and type, since
  the aliased-`Data.Foldable` fix: os-string, and everything over it, failed
  to build again.
- Empty declarations in an explicit-brace class or instance body (`where
  { ; {-# INLINE f #-} ; … }`) did not parse.
- `-- ^` doc comments between positional constructor fields stopped the
  field list (vector's `MVector {-# UNPACK #-} !Int -- ^ offset`).
- A left section of a whole infix expression, `(length v - 1 -)`, did not
  parse.
- A class method under visible type applications (`measure @Box @Char`,
  vector's `coerce (G.basicLength @MV.MVector @a)`) had no type at its
  occurrence and reached code generation unresolved.
- A module's own top-level function named like a `Foldable` consumer
  (`toList`, `mapM_`, `sum`, …) was rewritten into the builtin over a
  container, and the program crashed (vector's stream `toList`).
- An `Int`-valued `case` on a `Bool` compared with `minBound` or `maxBound`
  was taken for a `Bool` and crashed.
- A wildcard binding `_ = e` (in a `let`, a `do` block's `let`, or a
  `where`) was a parse error.
- A constraint on a type family application (`describe :: C (Mut v) =>
  v -> String`) found no instance at a call (`describe Box` needs
  `C (Mut Box)`, which is `C MBox`), and the program crashed. Dictionary
  resolution now reduces families in a constraint's arguments first.
- An injective type family's result and annotation (`type family F a =
  (r :: k) | r -> a`, TypeFamilyDependencies) did not parse (vector's
  `Mutable`); the result's kind is the family's, the annotation is read
  and not used.
- An arithmetic sequence (`[x .. y]`) called whatever `enumFromTo` was in
  scope, so in a module defining its own (vector-stream's streams) it did
  not type-check. It is always the Prelude's `Enum` method, as in GHC.
- `import Data.Foldable as Foldable` (unqualified, with an alias) renamed
  the Prelude's `foldr` in scope to `Data.Foldable.foldr`, which nothing
  implements, so any `foldr` failed code generation. A builtin keeps its
  own name unless the module's name for it is itself a builtin. primitive
  now builds.
- Record fields sharing a signature (`a, b :: Int`, also across lines as in
  old-locale's `TimeLocale`) did not parse.
- A doc comment at an instance or class body's indentation after its last
  item (`  -- | …` before the next declaration) was a parse error
  (indexed-profunctors).
- A program's own type named `Unit` showed its values as `()`.
- `Data.Functor.Constant` is in the bundled transformers library, and
  `GHC.Base`/`GHC.Char` export `unsafeChr` (vector-stream).
- `F.sum`, `F.product`, `F.maximum`, `F.minimum` and `F.elem` under a
  qualified `Data.Foldable` import were stubs that failed code generation
  (primitive's SmallArray); they are now the Prelude's folds, which reach a
  user `Foldable` instance too.
- `import GHC.Types (…)` was "could not find module"; `GHC.Types` now
  imports bhc's builtin types and `SPEC` (vector-stream). `ZipList` is in
  `Control.Applicative` (indexed-traversable). Both are bundled modules
  under the closure IO model.
- `Fail.fail` through `import qualified Control.Monad.Fail as Fail` warned
  "stub function used (external package not implemented)" although it ran;
  it is now bound to the Prelude's `fail`.
- In a whole-program build, a constructor imported from a sibling module
  gave the checker a fresh variable for every field of a parameterless
  type, so `Path mempty` had no `mempty` instance to pick and `a <> b` on
  its fields none either (filepath's OsPath modules from source). Its
  declared field types now come with it, as they already do through `.bhi`
  interfaces (closure IO model).
- `return` as an operand of `<|>` deep in a `do` block ran in IO, not the
  monad `<|>` was used at (`atomically (retry <|> return x)` as a third
  statement crashed, #175). A type with an unsolved part (`STM ?`) now still
  carries its known monad to the operands.
- A function polymorphic in its exception type (`thr :: Exception e => e
  -> IO a`) never threw at base's own exception types: the call passed no
  `Exception` dictionary, so the argument filled the dictionary's slot
  (#174). Base's types now get the (empty) dictionary, and `throwIO` at an
  unknown type throws an existing exception object as it is, so
  `try @IOException (thr (userError …))` catches it.
- Eager IO model: `==` between a Bool from a constructor field and a Bool
  argument compared the two words, so `False == False` was False (#160).
  Bool `==` and `/=` now compare tags.
- Rational ordering compared addresses in several places (#163): `min`,
  `max`, `maximum`, `minimum`, and a comparison in a section or lambda over
  `[Rational]`; a bare integer literal in a `[Rational]` was a machine int
  that crashed the comparison. All now compare by value.
- A local recursive binding that builds cyclic data (`let xs = 1 : xs`,
  `let r = Ring 1 (Ring 2 r)`) crashed, and `fix f` was lowered as `f`
  (#182). The constructor cell is now allocated before its fields, and
  `fix (\v -> body)` is the recursive binding `let v = body in v`.
- A list comprehension with a refutable pattern (`[x | Just x <- ms]`)
  left its element type uninferred, so bound through `return` and printed
  it showed as an address (#180).
- `import Prelude (Bool (..), …)`: an explicit Prelude list with a
  `T (..)` item put every Prelude name in scope, so an imported `null` or
  `span` lost to the Prelude's (filepath's OsPath modules). `T (..)` now
  brings T's constructors, or a class's methods.
- A handler for an exception type of the program's own caught every
  exception (any type but the five builtin ones fell to the catch-all), so
  `catch act (\(_ :: Boom) -> …)` also took an `ErrorCall` or another
  type's exception and then failed to match it. A user exception now
  carries a tag from its type's name where it is thrown (`throw`,
  `throwIO`, `throwTo`, `toException`), and a handler takes the type from
  `catch`'s own type; one thrown where its type was not known still reaches
  any handler (closure IO model).
- A foreign import of a C function codegen itself declares (an RTS
  function) was declared a second time and renamed `name.1`, which links
  nowhere; it reuses the declaration.
- `traverse`/`sequenceA` (and the discarding forms) at an Applicative with
  no Monad instance, async's `Concurrently`, ran no actions: they now go
  through its `pure`/`fmap`/`<*>` (closure IO model), also point-free and
  over a `Traversable` variable. In an instance method, `pure = Conc .
  return` took the instance's own `pure` for the inner `return`, IO's.
  With both, `mapConcurrently` works, and a program using async's `async`,
  `wait`, `concurrently`, `race`, `mapConcurrently` and `cancel` runs
  correctly.

- With two constraints of one class in an instance context (`instance
  (GSum a, GSum b) => …`), a method used at `a` could take `b`'s
  dictionary and compute the wrong result.
- A data family instance's constructors were not registered for code
  generation (a nullary one used as a value was "not implemented") nor
  exported under the family's `(..)`.
- `Data.Set.foldl` had `foldr`'s type.
- A builtin table's type name, bound as a stub constructor, blocked the
  constructor views (`Text`).
- A type application filled a signature's variables in the wrong order
  (`trySafe @SomeException` with `trySafe :: Exception e => IO a -> …`
  instantiated `a`); it now follows GHC: the context's variables first,
  within a module and across interfaces.
- `import Prelude hiding (x)` written after another import of `x` brought
  the Prelude's `x` back; a name the module hides from the Prelude can now
  be taken by a (re-exporting) import.
- A multi-way `if` inside a guard took the enclosing guard's next
  alternative as one of its own.
- `f a@(negate -> n) b = …` never bound `n` (a view pattern under an
  as-pattern was matched as a wildcard).
- A qualified name with no builtin of its own (`List.foldl1'`) resolved to
  the module's own definition of the bare name.
- In a whole-program build, a library function named like a builtin
  (`filter`, `foldr`) was compiled as the builtin.
- `case e of () -> x` evaluated to 0 when `e` came from the runtime
  (`unsafePerformIO (putStrLn s)`): `()`'s one alternative now matches
  without a tag test.
- A method name two classes declare (`lift`: transformers' `MonadTrans` and
  Template Haskell's `Lift`) is resolved by the reference's own scheme.
- `showsPrec`/`showList` used as values inside a `Show a => Show (T a)`
  instance were stubs.
- A name a module re-exports, defined by two modules (`prec` in ReadPrec
  and in `GHC.Generics`), named the wrong one in a whole-program build when
  the re-exporter was compiled before the second definer.
- A library's own `lex` (or any of its definitions named like the builtin
  `lex`) was compiled as the Prelude's lexer.
- A constrained value passed as an operand (`lexP >> (readPrec :: ReadPrec
  Bool)`) takes its dictionary at its own type, not the operand position's.
- `showsPrec` used as a value at a type with variables
  (`liftShowsPrec _ _ = showsPrec`) shows by the type's descriptor; it was
  an unimplemented stub.
- `==`, `compare` and the derived `Enum`/`Bounded` methods of a type from
  another module: `==` compared addresses (False for equal values with
  fields), and `[minBound .. maxBound]` at an imported enumeration never
  ended.
- GADT constructors are in a module's interface, and visible to a module
  that imports it from source; under `-c` none were.
- A guard that falls through to the next equation sees its clause's
  `where` bindings.
- A class method with a default signature (`DefaultSignatures`) no longer
  demands the default's constraints at every use.
- A local function used once as a value (`get = getWord8 >>= toBool
  where toBool …`) keeps its monad, so its `fail` resolves.
- Two dictionaries of one class in an instance context, told apart by
  scoped type annotations, are no longer confused.
- An instance method is checked at the type the class gives it when its
  head has variables too: `sumSize = Tagged 1` is a `Word64`.
- A constructor operator in parentheses (`(:&:)`, `(:*:)`) is a
  constructor; `NE.:|` resolves through a qualified import.
- A bundled module's names win over a builtin table's stubs.
- `Data.Foldable`'s `mapM_`, `forM_`, `sequence_` and `sequenceA_` through
  a qualified import.
- Class-polymorphic numeric code at `Double`, `Float` and `Integer`:
  `sum`/`product` in a specialized copy added machine ints (the copy spells
  the list type `[] a`), and `divMod`, `quotRem`, `gcd` and `lcm` did not
  make a binding specialize, so `halve :: Integral a => …` crashed at
  `Integer`.
- `[minBound .. maxBound]` in an `(Enum a, Bounded a) =>` binding of the
  same module, at `Bool`, `Ordering` or an enumeration: its specialized copy
  kept the checker's types unsubstituted, and enumerated from an address
  (it never ended). From another module it is still wrong at `Bool` and
  `Ordering`: the library's Core does not carry the builtins' types.
- `throw` has its type `e -> a` (any result, not only an IO action), so
  pure code and STM transactions can throw (#177).
- A qualified builtin (`E.throw` under `import qualified Control.Exception
  as E`) means the builtin even when the module defines a function of the
  same name; it resolved to the module's own.
- `# define NAME ()` is an object-like macro whose body is `()`; any `(`
  on the line made it a malformed function-like one.
- A name a module re-exports from a module bhc provides (binary's
  `Data.Binary.Builder` re-exporting `toLazyByteString`) is that builtin in
  importers; it was an unimplemented placeholder.
- Pragmas followed by a documented declaration (`{-# INLINE … #-}`,
  `{-# RULES … #-}`, then `-- | …`) parse; the doc comment was rejected.
- An operator method defined as `(*) = …`, `(%) = …` or infix `a - b = …`
  parses.
- On WebAssembly, `show` and `print` of a `Char` give `'x'` (with GHC's
  escapes); they printed the character's code.
- A function without a type signature is generalized over its numeric
  classes, as in Haskell: `f a = 1 - a` is `Num a => a -> a`. It was fixed
  at `Int` (`f 0.25` was rejected), and where it did generalize, its
  `Double` copy kept `Int` literals and computed garbage (`g a = a + 1` at
  `2.5` printed an integer) (#187).
- A class-polymorphic function that calls another one doing arithmetic
  (`hue h = h \`mod'\` 360`, a polymorphic `<>` through a user instance)
  is specialized too, so the callee runs at the caller's type; it ran the
  generic body and printed wrong values at `Double` (#187).
- A function over two numeric type variables (`dm :: (RealFrac a,
  Integral b) => …`, `fromIntegral k * x`) is specialized with each
  occurrence at its own resolved type; it was compiled once and computed
  wrong values at `Double` (#187). Not yet for library functions, so the
  bundled `Data.Fixed`'s `div'`/`divMod'` return an `Int`.
- `^` in a class-polymorphic function: its `Double` copy counted the
  exponent down from `3.0` and never stopped.
- A fractional value where a class-polymorphic body expects a machine word
  is stored as its bits instead of failing code generation.
- A type a module re-exports without its constructors (`module Data.Colour
  (Colour)`) no longer brings them into importers under `-c`; `colour`'s
  `RGB` constructor shadowed another module's.
- A qualified lazy ByteString type in a signature (`L.ByteString` under
  `import qualified Data.ByteString.Lazy as L`) is the lazy type; it was the
  strict one; so is a bare `ByteString` in a module that imports the type
  unqualified from `Data.ByteString.Lazy` (pandoc's `Text.Pandoc.PDF`). The
  lazy `Char8` functions and the lazy Text encodings (`encodeUtf8`,
  `decodeUtf8`, `decodeUtf8'`, `decodeUtf8With`) are typed with lazy
  ByteStrings, as the runtime implements them.
- A program of several source files that imports a bundled module
  (`Data.Monoid`) compiles that module; it was treated as a builtin, and
  `getAlt` stopped compilation as unimplemented.
- An imported constructor's application (`Box True`) is typed at its
  resolved type when the constructor's own leaves a variable open.
- Under `-c` (package builds) `Data.Monoid` and `Data.Semigroup` are the
  bundled modules, compiled into the library package: `mempty :: Any` was
  unimplemented. data-default builds.
- `Data.Monoid` and `Data.Semigroup` name the builtin classes' methods in
  their exports (`Mon.mappend`, `Semigroup.sconcat`), bound to the
  Prelude's; `Data.Monoid` has `Alt` (at `Maybe` and lists) and
  `Data.Semigroup` has `Arg`, `ArgMin`, `ArgMax`.
- A default signature's constraints reach other modules through the
  interface, so `instance Def Cfg` in one module uses a generic default
  declared in another.
- `GHC.Generics` is real (spec/BHC-BRIEF-0010, closure IO model): the
  representation types (`V1`, `U1`, `K1`, `M1`, `:+:`, `:*:`, `Par1`,
  `Rec1`, `:.:`), `Generic`/`Generic1` with `Rep`/`Rep1`, and the metadata
  classes. `deriving Generic` gives `Rep` with `datatypeName`, `conName`,
  `conIsRecord` and `selName`; sums and products are split as GHC splits
  them. A generic default through `DefaultSignatures` works (`default def ::
  (Generic a, GDefault (Rep a)) => a`).
- Default method signatures (`DefaultSignatures`) are kept: the default is
  checked at its signature and takes its constraints' dictionaries.
- `Foreign.C.Types` (closure IO model): the C types are newtypes with the
  numeric classes of their size, shown as numbers; `nullFunPtr` is a
  `FunPtr`.
- `Ordering`, `IntMap`, `IntSet`, `Seq` and `Proxy` have `mempty`/`<>`.
- `==`, `compare` and the orderings at a parameterized type compare its
  parameters at their types (spec/BHC-BRIEF-0009), for derived and
  hand-written instances, local or imported: `P "ab" == P "ab"` with
  `data P a = P a deriving Eq` was `False`, as was `C "ab" == C "ab"` under
  `instance Eq a => Eq (C a)`. The runtime compares by type descriptor.
  The eager IO model leaves some `==` at a derived type untyped, which keeps
  the old behaviour there.
- A hand-written `Show` instance over a parameterized type shows its
  parameters at their types (spec/BHC-BRIEF-0008): `instance Show a => Show
  (C a)` printed a `Double` as its bits, a `Char` as a number and a pair or
  `String` as an address. `Data.Array` and `Data.Complex` show correctly.
- A data constructor imported from a module compiled in the same build has
  its declared type: `Mk (1 :: Double) 2` stored the `2` as an `Int`, and
  `Mk (1 :: Double) (2 :: Int)` was accepted.
- A `Show` instance written by hand in another module is used by `print`
  and `show`; they printed a blank line or the value's address.
- An instance with two context dictionaries of one class (`instance (G f,
  G h) => G (f :*: h)`) selects each method from the right one; both used
  the last, and a generic instance crashed.
- A type family applied to more arguments than it takes (`Rep a x`) is not
  decomposed in unification: `to (from x)` bound `a` to the representation.
- At a ground instance (`instance Default Int8`) a method is checked at its
  expected type: `def = 0` was an `Int`.
- Instances a newtype derives through its wrapped type (`Num`, `Integral`,
  …) are visible to importing modules, and an imported hand-written
  `Bounded` is used.
- Constant folding of `negate` wraps instead of panicking the compiler
  (`-9223372036854775808`).
- With two dictionaries of one class in scope (`f :: (Ix i, Ix j) => …`),
  each method use selects from the dictionary for its own type; both used
  the last one (wrong results, a segfault in `ixmap`).
- `[l .. u]` at `Int32`, and `ord` of a `Char` bound by a pattern, failed
  LLVM verification (an `i32` met a word).
- An `undefined` argument is not evaluated before the call
  (`sizeOf (undefined :: T)` through a `Storable` dictionary raised it).
- A strict ByteString's elements are `Word8` (`head`, `last`, `index`,
  `pack`, `unpack`, `cons`, `snoc`, `elem`, `singleton`), as in base; they
  were `Int`.
- A strict ByteString inside a tuple or `Just` shows as its string; it
  showed as an address.
- `print` of a sized integer (`Int8` … `Word64`) computed at run time prints
  it; it printed an empty line or crashed (`print (fromIntegral n :: Int8)`).
- `maxBound`/`minBound` at `Word8`, `Word16` and `Word32` are their own
  (they were `Int`'s).
- The cached library package of `-c` builds is keyed by the compiler build
  as well as its version, so a rebuilt compiler does not reuse one an older
  build made.

## [0.2.34] - 2026-11-23

### Added

- The `ST` monad works in compiled programs: `Control.Monad.ST`,
  `Control.Monad.ST.Strict`, `Control.Monad.ST.Unsafe` and `Data.STRef` are
  a bundled Haskell library, as stm is. `runST`, `newSTRef` and the rest
  were stubs.
- `fail` in `IO` throws `userError` (and in Template Haskell's `Q`); it
  failed code generation. At `Maybe` and lists it was already `Nothing` and
  `[]`.
- Separate compilation (`-c`, what hx uses) can call the libraries bhc
  bundles as Haskell source: transformers/mtl, stm and ST. On first use bhc
  compiles them into a cached package (interfaces and objects, in the temp
  directory, keyed by their sources and the compiler version) and resolves
  imports from it; before, a `-c` build loaded their source only for names,
  and every call failed with "is not implemented by bhc" (#179). With it,
  `unliftio-core` and `mtl-compat` build through hx.
- `Control.Monad.Trans.Cont` (`ContT`, `callCC`, `evalContT`, `reset`,
  `shift`) and `Control.Monad.Fix` (`MonadFix` with instances for `Maybe`,
  lists and `IO`; knots through a constructor still fail, #182).
- A `Foldable` instance that defines only `foldMap` works: `foldMap` gets
  the `Monoid` dictionary of its result (also inside its local helpers), and
  `sum`, `length`, `elem`, `foldr` and the other folds go through it. A
  `foldMap` that used `mempty` failed code generation, and the folds ignored
  the instance (#183).
- `lift` inside an instance of a multi-parameter class for a user
  transformer (`instance MonadState s m => MonadState s (CatchT m) where
  get = lift get`) calls that transformer's `lift`; it failed code
  generation. With these, the `exceptions` package builds through hx.
- `GHC.Stack`'s operations compile: bhc keeps no call stacks, so a stack is
  empty, `withFrozenCallStack` is the identity, and `emptyCallStack` is
  exported.
- The transformers library has `Control.Monad.Trans.Identity`,
  `Control.Monad.Trans.Accum`, `liftCatch` for `StateT`, and the module
  names `Control.Monad.Trans.State.Lazy`, `Control.Monad.Trans.Writer.Lazy`
  and `Control.Monad.Trans.RWS.Lazy` (the same types as the strict ones, as
  `Control.Monad.Trans.State` already was).

### Fixed

- Type equality constraints parse, with or without parentheses, in
  instance heads (`instance e ~ SomeException => MonadThrow (Either e)`)
  and in signatures (`f :: a ~ Int => a -> a`). An equality with a type
  variable on one side fixes that variable. This was the first error of the
  `exceptions` package (#176).
- A library module made of re-exports
  (`module Control.Monad.Trans.State (module Control.Monad.Trans.State.Strict)`)
  exported nothing under `-c`, so `import Control.Monad.Trans.State` in a
  package built through hx brought in no names.
- `#if MIN_VERSION_transformers(…)` and the other version macros are defined
  for every package bhc provides (transformers, mtl, stm, array, deepseq,
  directory, filepath, ghc-prim), at the versions hx reports for them. An
  undefined one read as 0 and selected code for old releases.

## [0.2.33] - 2026-11-23

### Added

- The browser playground compiles with bhc itself: the parser, type checker,
  Core optimizer and WebAssembly backend, built for the browser, compile a
  program as `bhc --target=wasi` does, and the page runs the module. Errors
  are rendered as `bhc` prints them, with their codes and `bhc explain`'s
  text. The playground was a Core interpreter that could not print from
  `IO`. Of the 152 programs the WASM test suite runs, 150 give the same
  output through the playground's compiler.
- The WebAssembly backend supports function composition (`f . g`).
- Software transactional memory works in compiled programs. `atomically`,
  `TVar`, `retry`, `orElse` and the rest were stubs that compiled to nothing.
  They are now an ordinary Haskell library bundled with the compiler, with
  the stm package's modules and API: `Control.Monad.STM`,
  `Control.Concurrent.STM` and its `TVar`, `TMVar`, `TChan`, `TQueue`,
  `TBQueue` and `TSem` modules (not `TArray`). A transaction holds one global
  lock while it runs and undoes its writes when it retries or throws; a
  transaction blocked in `retry` waits until another commits a write. Like
  the transformers library, it is compiled from source both in whole-program
  builds and under `-c`, so packages that depend on `stm` can build with hx
  once hx treats `stm` as a package bhc provides. Capacities that the stm
  package takes as `Natural` are `Int`, and there is no `mkWeakTVar`.

### Changed

- `bhc-codegen`'s LLVM backend is behind an `llvm` feature (on by default),
  so the WebAssembly backend builds without LLVM.
- The Core optimization passes (simplifier, demand analysis and
  worker/wrapper, dictionary specialization, fold fusion) run from one
  function, `bhc_core::pipeline::optimize_module`, which the driver and the
  playground share.

### Fixed

- Calling a function that is ⊥ (`g = error "…"`, then `g 1`), or running an
  IO action that is ⊥ through `restore`, crashed with a segmentation fault
  instead of throwing. Both now throw, and `try`/`catch` see the exception.

## [0.2.32] - 2026-11-22

### Fixed

- An installed bhc links programs. It looked for its runtime libraries only
  in the `target/` directories of the source tree it was built from, so a
  release unpacked anywhere else failed with "library 'bhc_rts' not found".
  It now also searches `lib/` beside the binary (the release archive),
  `../lib` (`~/.bhc/bin` and `~/.bhc/lib`, the install script's layout) and
  `$BHC_LIB_DIR`.
- `pretty` builds through hx: comparing two `Rational`s (`<`, `>`, `compare`)
  failed LLVM verification ("Both operands to ICmp instruction are not of the
  same type"), which stopped `Text.PrettyPrint.Annotated.HughesPJClass` and
  with it 154 packages in the compatibility index.
- A `Rational` inside a list, tuple or `Maybe` is shown as `3 % 4` rather
  than its address, `Just (3 % 4)` in parentheses, and a negative one as
  GHC writes it: `(-1) % 2`.

## [0.2.31] - 2026-11-22

### Changed

- A hundred small programs that GHC rejects, in the style of its
  `should_fail` tests, are in the test suite (`fixtures/rejected/corpus`),
  each with the error it must give. bhc rejects all 100; it rejected 77 at
  0.2.30 (#97).
- Lowering's errors (an unbound name, conflicting definitions) are shown
  like type errors, with an error code, file, line, column and the source
  line; they were a bare numbered list. E0011, E0012 and E0013 have
  explanations (#146).
- Type mismatch and infinite-type messages write types as Haskell does
  (`Map a b`, `a -> Maybe a`) instead of `((Map a) b)`, and an infinite
  type names its variable `a` rather than `t1073742357` (#146).
- Type and parse errors are printed with the file, line and column, the
  source line with the offending part underlined, the label and any notes,
  in the style of rustc (in colour on a terminal). They were printed as
  `1: message [span FullSpan { file: FileId(0), span: Span { lo: BytePos(99),
  ... } }]`. Type variables in messages are named `a`, `b`, ... instead of
  `t1073742361`, function types read `(a -> b -> c)`, and an unbound name is
  named instead of printed as `DefId(1234)` (#146).
- The non-exhaustive and redundant pattern warnings are printed the same
  way, pointing at the definition or at the equation that is never reached.
  They were plain text with no location.
- Errors carry a stable code (`error[E0040]: No instance for ...`), and
  `bhc explain E0040` explains it with an example and its fix; `bhc explain`
  lists the codes. Every code the type checker uses is explained, and a
  test keeps it so.
- Warnings have GHC's flags: `-Wall`, `-Werror`, `-W<name>`, `-Wno-<name>`
  and `-w`, read in order. `-Wall` adds `-Wmissing-signatures`, which
  reports a top-level binding with no signature and the type bhc inferred
  for it (`W0002`). The other warnings, on by default as before, are
  `incomplete-patterns` (`W0040`), `overlapping-patterns` (`W0041`),
  `unsupported-extensions`, `missing-modules`, `unexported-imports` and
  bhc's own `bhc-stubs`, `bhc-splices`, `bhc-deriving`,
  `bhc-unimplemented` and `bhc-extensions`. `-Werror` fails the build when
  any is shown. A module's `{-# OPTIONS_GHC #-}` warning flags (`-W...`,
  `-w`, `-fwarn-...`, `-fno-warn-...`) apply after the command line's; its
  `-Werror` leaves the `bhc-*` warnings non-fatal, as GHC never reports
  them. The
  `--Wall` and `--Werror` flags existed but were never read. Lowering's
  warnings are printed with their location like the others.
- `-Wunused-matches` (`W0012`), `-Wunused-local-binds` (`W0011`) and
  `-Wunused-top-binds` (`W0010`), all in `-Wall`: a pattern variable, a
  `let` or `where` binding, or an unexported top-level binding that nothing
  uses. Names starting with `_`, record fields bound by a pun or `{..}`,
  and record field selectors are not reported.
- `--error-format=json` prints each error and warning as one JSON object
  per line on standard error, with its code, severity, message, notes and
  spans (file, line and column), for editors and CI. It and the `-W`
  flags also work after a subcommand (`bhc check -Wall`).
- The language server no longer links error codes to `bhc.dev`, which does
  not exist; its hover names the code's explanation and `bhc explain`.
- `bhc check` ends with "`<file>` failed to check" instead of "Type checking
  failed", which it also said for a parse error, and error counts read
  "1 error".

### Fixed

- The `pretty` package builds and renders correctly. It blocked 130 of the
  238 packages in the compatibility index (arcanist.sh/bhc/packages); the
  fixes below came from it.
- Record construction with the fields written in another order than the
  declaration's (`Style { lineLength = 100, mode = PageMode }`) stored them
  in the written order, so selectors read the wrong field and the program
  crashed or printed garbage. A field left out is now an error only when
  it is used, as in GHC.
- `{-# UNPACK #-}` before a positional constructor field
  (`Nest {-# UNPACK #-} !Int (Doc a)`) and a backticked constructor in a
  pattern (``p `Union` q``) were parse errors.
- An as-pattern on an equation with guards (`f p@(Beside ..) g | ... `) made
  a value of another constructor fail with "Non-exhaustive patterns" instead
  of trying the next equation.
- An empty record pattern on a constructor without field names
  (`aboveNest (Beside {}) ...`) gave the constructor zero fields everywhere
  in the module, so building it lost its fields and reading them crashed.
- A module's own top-level function named like a class method (pretty's
  `(<>)`, with Prelude's hidden) was called through the class, so an
  instance defined with it (`instance Semigroup Doc where (<>) = (HughesPJ.<>)`)
  called itself forever.
- `newtype Doc = Doc (Ann.Doc ())`, a type wrapping an imported type of the
  same name, was rejected with a kind error: types are identified by name,
  and the local `Doc` was taken for `Ann.Doc`.
- A source module that re-exports a builtin class (`Semigroup(..)`, as
  bhc's own `Data.Semigroup` does) did not export its methods, so
  `import Data.Semigroup (Semigroup((<>)))` failed; imported, the method
  had no type, and `(Semi.<>) (Foo 1) (Foo 2)` printed the newtype's `Int`.
- A source file on the import path is used instead of a builtin stub of
  the same module name (`Text.PrettyPrint`), so a package that ships that
  module builds with its own code.
- An exception that escapes every handler ends the program with its
  message and exit code 1 as soon as it is thrown. It used to propagate as
  a null value, and code that read it (`putStrLn (f x)`, `length`, `++`
  where `f x` calls `error`) crashed with a segmentation fault.
- A definition that needs a standard class on one of its signature's type
  variables is rejected unless the signature's context gives it:
  `increment :: a -> a; increment x = x + 1` reports "No instance for
  `Num a` in `increment`". The constraint used to be defaulted, so the
  function silently worked only at `Int` or `Double` (#97).
- `succ`, `pred`, `toEnum` and `fromEnum`, `even`, `odd`, `div`, `mod` and the
  other `Integral` operations, and `round`, `truncate`, `floor` and `ceiling`
  are checked against their class: `succ "x"`, `even 'c'`, `(2 :: Int) / 3`
  and `div 2.5 2` are `No instance` errors instead of running on the wrong
  representation (#97).
- `fromEnum`, `succ`, `pred`, `minBound`, `maxBound` and ranges such as
  `[LT ..]` at `Bool`, `Ordering` and `()`: `fromEnum True` and
  `map fromEnum [LT, GT]` gave addresses, `pred GT` was `GT`, `[LT ..]` and
  `[minBound .. maxBound :: Bool]` printed nothing, and `minBound :: Bool`
  was `Int`'s bound. `minBound` and `maxBound` also pick the right type when
  a program derives `Bounded` for more than one type.
- `succ` and `pred` at `Integer`, and `recip` at `Double`, crashed.
- A fractional operation's operand defaults to `Double`: `(2 ** 3, n)` and
  `(fromIntegral n / 4, n)` showed the Double's bits as an `Int`.
- `sqrt`, `exp`, `log`, the trigonometric and hyperbolic functions,
  `atan2`, `logBase`, `isNaN` and `isInfinite` work at `Float`: they were
  typed at `Double` only, so `sqrt (2 :: Float)` was a type error. At `Float`
  the result has `Float` precision and prints as one, and at `Int` the call
  is a `No instance for Floating Int` error.
- `<>`, `mappend` and `mconcat` at a number, `Bool` or `Char`, and a number
  used as a container (`length 1` asks for `Num (t a)` at a container type
  nothing determines) are type errors. They type-checked and then failed
  in code generation with "`<>` is not implemented by bhc" or "length
  expects a list".
- A class operation at a type that reaches it through a chain of type
  variables is checked: `half :: Int -> Int; half n = n / 2` compiled, as
  the check looked only one step down the chain.
- `Map` and `Set` arguments are checked: `M.lookup 1 [1]` and a
  `Map Int Int` parameter given `True` type-checked, because a mismatch
  against a type the checker had not registered was taken for a stubbed
  library type (#97).
- `Data.IORef`'s operations have their real types (`readIORef :: IORef a ->
  IO a`); imported, they were untyped, so `writeIORef r "x"` on an
  `IORef Int` compiled (#97).
- `mempty` is checked against `Monoid`, and `realToFrac` and `toRational`
  against `Real`: `mempty :: Int` and `realToFrac True` compiled (#97).
- Two equations of a name without arguments (`f = 1; f = 2`) are a
  "conflicting definitions" error (E0012), and equations with different
  numbers of arguments are an error (E0013), as in GHC (#97).
- `Double` keys in `Data.Set` and `Data.Map` order as numbers: they were
  compared as machine words, so negative keys sorted in reverse and `0.0`
  and `-0.0` were two keys. `compare` on two `Double`s that reach it boxed
  had the same fault. `Set.findMin` and `Set.findMax` compile (#157).
- Arithmetic and comparison on `Double` fields bound by a `case`
  alternative or a lambda pattern: `\case R w h -> w * h` gave `0.0`, and
  two negative doubles compared in reverse.
- `Map` and `Set` functions partially applied or passed as values compare
  `String` and `Text` keys by content. They compared by address, so every
  inserted key was distinct and lookups found nothing.

## [0.2.30] - 2026-11-20

A program bhc cannot run correctly no longer compiles: a function bhc does
not implement is a compile error that names it, and the type checker checks
kinds, signatures, instances and numeric literals. A runtime panic is one
line asking for a bug report. Many library and code generation fixes from the
pandoc work, and CI is green again on every job.

### Added

- `(**)`, `(^^)` and `realToFrac`, which aborted as stubs, and the Prelude's
  `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`,
  `atanh`, `logBase`, `isNaN` and `isInfinite`, which were not in scope.
- `putStr` and `putStrLn` for `Data.ByteString` and `Data.ByteString.Char8`
  (the bytes as they are, to stdout), and `map` for both.
- `Numeric.showFFloat`, `showHex` and `showOct`, which aborted as stubs.
  `showFFloat` rounds the shortest decimal digits as GHC does (half to even
  when exactly half).
- `Text.Printf.printf` with a literal format string: `%d %s %c %f %x %%`,
  precision, width and the `-`/`0` flags, as an `IO` action or a `String`.
  A computed format, `%e` and `%g` are still unimplemented.
- Release archives include `bhci`, the REPL that `bhc repl` starts, and `bhi`,
  the IR inspector; the install script and the Homebrew formula install them
  (#50).
- The release workflow updates the Homebrew formula in `arcanist-sh/homebrew-tap`
  (`scripts/homebrew-formula.sh`), which installs every `libbhc_*.a` instead of
  only the RTS (#47). It needs a `HOMEBREW_TAP_TOKEN` secret, and prints the
  formula to apply by hand without one.

- `unsafePerformIO`, `unsafeDupablePerformIO`, `Debug.Trace.trace` and
  `traceIO` run; they were stubs that aborted. `trace` writes its message to
  stderr before its value is evaluated.
- `traceShow`, `traceShowId`, `traceM` and `traceShowM` run too, defined as
  in base through `trace` and `show`, so a user type's derived `Show` works.
- An E2E fixture may give an `expected_stderr.txt`, checked like
  `expected.txt`.

### Changed

- A program that would reach a function bhc does not implement no longer
  compiles and aborts when it gets there: it is a compile error naming the
  function. `--allow-stubs` or `BHC_ALLOW_STUBS=1` builds it anyway. The
  WebAssembly backend likewise rejects a call it would have compiled as `0`
  (#99).
- A Template Haskell splice that is skipped, and `deriving (Data)`, `(Ix)`
  or `(Lift)`, which bhc cannot derive, give a warning (#99).

### Fixed

- Negating a `Double` held in a variable (`negate x`, `-x`), and `signum` of
  one, did integer arithmetic on the double's bits: `negate 1.5` was `-3.0`.
  `abs` had the same fault for a lambda parameter.
- `fromIntegral`, `toInteger`, `(/)`, `negate`, `abs` and `signum` passed as
  function values at `Double` (`map fromIntegral xs`, `foldr (/) 1 xs`,
  `map negate xs`) did not convert or used integer arithmetic (#100, native
  only; the WebAssembly backend still rejects `fromIntegral` as a value).
- `floor`, `ceiling`, `round` and `truncate` at `Integer` crashed (the
  machine word was taken for a bignum), and would have saturated at 64 bits;
  they build the `Integer` from the double.
- In a module that defines its own `show` (or any other Prelude name), the
  qualified `Prelude.show` resolved to the module's definition, so one
  written in terms of the Prelude's called itself (#158).
- A module's own `==`, `<`, `+` and other operators the backend implements
  as primitives were ignored in favour of the primitive (#158).
- Importing a module the compiler provides twice (`import Prelude hiding
  (..)` with `import qualified Prelude`, or `Data.Set` both ways) logged
  "circular import detected".
- A `Float` returned from a function, or taken from a constructor field
  through one, was `0.0`: the value is stored as 64 bits and only the low 32
  were read. A `Float` inside a list, tuple, `Maybe` or a derived `Show` was
  shown as `0.0` for the same reason (#156).
- A `Float` below 0.1 or from 1.0e7 up was shown through its double
  (`1.0e-3 :: Float` as `1.0000000474974513e-3`), and an integer literal at
  `Float` inside a container as the float with the integer's bits.
- An instance declared at `String` (`instance Convert Int String`) was not
  found for `[Char]`, and the other way round (#108).
- An associated type of an instance at `[a]` (`type Elem [a] = a`) did not
  reduce at a concrete list, so a literal gave `No instance for Num (Elem
  [Int])`; after one use at `[Int]` every use at another element type was a
  type mismatch; and `print` of a value typed through the family showed
  numbers or addresses (#108).
- A module with a hand-written `Functor` (or `Show`, `Eq`, `Foldable`, …)
  instance whose method matches on another type's constructors (`Just`,
  `Nothing`) had those constructors taken for the instance's own type: every
  later `fmap g (Just x)` in the module ran the user's instance and gave a
  wrong result or crashed (#110).
- Inside an instance method, a method of the same class used at another type
  (`fmap g (p s)` at `Maybe` within `instance Functor Parser`) was resolved
  to the enclosing instance.
- `show`, `print`, `==`, `/=`, `<`, `<=`, `>`, `>=`, `max` and `min` used at
  a function type are a type error (`No instance for Show (Int -> Int)`).
  `print id` compiled and printed an empty line (#106).
- `Data.ByteString.Char8`: every function aborted as an unimplemented stub.
  `pack`, `unpack`, `length`, `null`, `empty`, `singleton`, `append`, `cons`,
  `snoc`, `head`, `last`, `tail`, `init`, `take`, `drop`, `reverse`, `elem`,
  `index`, `isPrefixOf`, `isSuffixOf`, `readFile` and `writeFile` are the
  strict ByteString primitives at `Char`; `BC.putStrLn` was not exported
  (#109).
- `==` and `/=` on two ByteStrings compared their handles (always unequal),
  and `show`/`print` of one printed the handle's contents.
- `BC.snoc` had `cons`'s argument order and `BC.index` answered an `Int`.
- An exception inside a container was shown as an address: `print r` for
  `r :: Either ArithException Int` printed `Left 4387778608`, and likewise
  for `IOException` and in lists, tuples and `Maybe` (#103).
- `Data.Set`'s `map`, `insert`, `delete`, `union`, `intersection`,
  `difference`, `isSubsetOf`, `isProperSubsetOf`, `deleteMin`, `deleteMax`
  and `empty` had permissive types (`map :: (a -> b) -> a -> b`), so
  `S.map (+ 1) s` was rejected with `No instance for Num (Set Int)` (#102).
- `Set.filter`, `Map.filter` and `Map.filterWithKey` with a comparison as the
  predicate (`S.filter (> 2) s`) crashed: the result of a comparison was
  read as a `Bool` object.
- `read`, `readMaybe` and `reads` at a data type that derives `Read`
  (enumerations, constructors with fields, records, recursive and
  parameterized types, newtypes), at tuples, nested lists, `Maybe`, `Either`,
  `Integer`, `Bool`, `Ordering` and `()` aborted with `no parse` or read the
  wrong thing; they parse what a derived `Read` accepts (#105, native only,
  for types declared in the module being compiled).
- `Data.Map` and `Data.Set` operations whose key is a lambda parameter
  (`foldl' (\m w -> M.insertWith (+) w 1 m) M.empty ws`) compared `String`,
  `Text` and enumeration keys by address, so equal keys were never merged or
  found (#101).
- Derived `Eq` and `Ord` on a recursive parameterized type (`data Tree a =
  Leaf | Node (Tree a) a (Tree a)`) compared the subtrees by address, so two
  equal trees built separately were unequal (#104).
- `Data.Foldable`'s `for_`, `traverse_`, `foldl'` and `foldMap`, imported by
  name, aborted as unimplemented stubs, on lists too.
- `foldl`, `foldl'` and `foldMap` over a type with a derived `Foldable`, and
  `mapM_ f =<< m` at one, walked the value as a list and crashed (#104).
- `data T :: Type -> Type where ...`, a GADT declaration with a kind signature
  in place of named parameters, is parsed (#107).
- Ranges over a derived `Enum`: `[x ..]`, `[x, y ..]` and `[x, y .. z]`
  step through the constructors (they were empty, one element, or a
  crash).
- `minBound`/`maxBound` at `Int`, the sized `Int`s and `Char` are their
  real bounds; with one user `Bounded` type in the program,
  `maxBound :: Int` was that type's last constructor.
- `round` rounds half to even, as Haskell does (`round 2.5` is 2).

- `import Data.Maybe` / `import Data.Either` keep the types of `lefts`,
  `rights`, `partitionEithers`, `catMaybes`, `mapMaybe` and the rest;
  `print (lefts es)` printed addresses.
- `Data.Map.foldrWithKey`, `foldlWithKey`, `mapWithKey` and
  `filterWithKey` have their real types; their results printed as
  addresses.
- `replicateM` works in any monad: in the list monad it is every
  combination (`replicateM 2 "ab"` is `["aa","ab","ba","bb"]`); it was
  typed at `IO` and printed nothing.

- `nub`, `group`, `elem`, `notElem`, `delete`, `union` and `intersect` at
  strings and at types with a derived `Eq` compare elements by content;
  they compared addresses (`nub ["a", "b", "a"]` kept both `"a"`s).
- A derived `Eq` compares a field of a ground type by that type:
  `P 1 "a" == P 1 "a"` compared the strings' addresses and was `False`.
- `xs \\ ys` removes the first equal element for each element of `ys`, as
  `Data.List` does; it removed every occurrence.

- `import Data.List` keeps the real types of `sort`, `sortBy`, `sortOn`,
  `nub`, `group`, `isPrefixOf` and the other list functions it re-exports;
  typed as placeholders, `print (sort xs)` at a user type printed
  addresses.
- `sort`, `maximum` and `minimum` at a type with a derived `Ord` use its
  `compare`; they compared boxed values by address.
- `comparing f` is `\a b -> compare (f a) (f b)` and `on op f` is
  `\a b -> op (f a) (f b)`: `sortBy (comparing area)` with a `Double` key
  was a type error, and ``groupBy ((==) `on` isDigit)`` crashed.
- A `Map`/`Set` built from `String` keys computed at run time
  (`M.fromListWith (+) [(w, 1) | w <- words s]`) merges equal keys.
- An unannotated fractional value defaults to `Double`, as in Haskell, and
  `show` of a `Float` narrows its value: `show 3.0` printed `"0"`, and
  `show (sqrt 2)` and `show pi` printed garbage.

- Prefix negation binds as Haskell's precedence 6: `-7 `mod` 3` is `-1`
  and `-2 ^ 2` is `-4`; the minus applied to the first term only.

- WebAssembly: `fromInteger` and `toInteger` are the identity (an `Integer`
  is an `Int` there) instead of an unknown function giving 0, and
  `fromIntegral` resolved at `Int -> Double` boxes the converted value, so a
  let-bound `x = fromIntegral k` prints `10.0` rather than `0.0`.

- `fromIntegral` from a machine integer to `Double`/`Float` converts the
  value itself. It relied on a float operator seeing the call, so bound
  first (`where x = fromIntegral k`, then `x / 4`), the integer's bits were
  read as a double and printed `1.0e-323`.

- `reads` at an enumeration with derived `Read` parses a constructor name
  and returns the rest of the input: `reads "Green rest" :: [(Color,
  String)]` is `[(Green," rest")]`. It read an `Int` and returned `[]`, so
  pandoc's `readExtension` (`reads ("Ext_" ++ name)`) found nothing.

- A local binding without a signature that converts a number,
  `where w = fromInteger n` used as an `Int`, takes the type its use gives
  it (the monomorphism restriction); the conversion compiled as the
  identity and `w + 1` added 1 to the `Integer`'s address.

- `import M (x)` warns when `M` does not export `x`
  (``warning: module `M` does not export `x` ``); the name was dropped
  silently. GHC rejects this. It stays a warning because some interfaces
  bhc provides are not complete.

- A top-level infix definition whose left operand is a constructor pattern,
  `TagOpen n as ~== TagOpen p ps = …` (tagsoup's `~==`), parses; it was
  "unexpected constructor, expected declaration". Under `BHC_IO_MODEL=eager`,
  `==` on two pattern-bound `String`s in a function with a guarded clause
  compared addresses; it is now typed from its operands.

- `mask $ \restore -> …` and `uninterruptibleMask` under
  `BHC_IO_MODEL=eager`: the body was called with its arguments swapped, so
  it ran twice and `restore` crashed. It now runs once and `restore` returns
  its action's result. The eager model still runs an IO action passed to a
  function at the call, so the action given to `restore` runs masked.

- WebAssembly: `show` of a `Maybe` that a call returns renders its payload by
  type, so `lookup 2 [(1, "a"), (2, "b")]` shows `Just "b"` rather than an
  address, and a negative payload is parenthesised. `fmap` over such a call
  takes the `Maybe` arm instead of yielding `Nothing`.

- `newMVar`, `putMVar`, `tryPutMVar`, `swapMVar` and `writeChan` no longer
  evaluate the value they store, as in GHC: `newMVar (error "x")` crashed at
  once. A stored computation runs when `takeMVar`, `readMVar`,
  `tryTakeMVar` or `readChan` first reads it, in the reading thread.

- A top-level list defined in terms of itself works: `ones = 1 : ones`
  segfaulted, `nats = 0 : map (+ 1) nats` overflowed the stack, and
  `fibs = 0 : 1 : zipWith (+) fibs (tail fibs)` crashed. Inside such a
  definition, a constructor field that uses it is built lazily, a list
  builtin defers a tail that is still being evaluated instead of reporting
  `<<loop>>`, and a reference made once the list exists reads the shared
  list, so `fibs !! n` takes linear time.

- A top-level constant (CAF) is computed once and shared by every use, as in
  GHC; it was recomputed at each use. A global `IORef` made with
  `unsafePerformIO (newIORef …)` is now one `IORef`. Constants whose type is
  or holds an IO action, or is unknown, are left as they were, and a CAF that
  throws throws again at its next use. `BHC_NO_CAF_MEMO=1` turns sharing off.

- Threads, `MVar`s and `Chan`s run under the eager IO model too
  (`BHC_IO_MODEL=eager`), with preemption, `throwTo` and `killThread`; they
  compiled to stubs that aborted. Under that model `>>=`, `>>` and `forever`
  now stop at an exception, thrown or thrown to the thread, so a throw also
  ends `forever`. `mask` with `restore` still does not run there (#91), and
  WebAssembly has no threads yet; the compile-time warning now names only that
  target (#75).

- Under the eager IO model, a recursive `Monad m =>` function called at IO,
  such as `cnt g n = cnt g (n - 1) >>= g`, gives its continuation the result
  instead of a thunk's address. The recursive call was delayed because it
  calls the function being defined; a call whose result type is `m a` (or a
  bare type variable, which #64 covered only where Core kept the type) is no
  longer delayed under that model, since a thunk cannot stand in for an
  action's raw result there (#65).

- On WebAssembly, a `Monad m =>` function called at IO runs: the backend
  knows the IO dictionary's methods (`>>=`, `>>`, `fmap`, `<*>`, `pure`) as
  values, tuple constructors up to 15 fields (dictionaries are tuples), and
  shows a value typed `Maybe Int`. Before, the dictionary held zeros and the
  program trapped (#65).

- A thread in a long pure computation no longer keeps the other threads from
  running: compiled code checks for preemption on function entry and at
  allocations, where a timer asks for it once per 20 ms slice, so recursion
  and loops that reach no IO step give way too. `killThread` reaches such a
  thread at its next IO step. A thread that needs a thunk another thread is
  evaluating waits for it instead of reporting `<<loop>>` (#75).

- `SHA256SUMS.txt` lists bare archive names, so `shasum -a 256 -c
  --ignore-missing SHA256SUMS.txt` works next to a download, and the install
  script verifies the archive against it before unpacking (#46).

- `mask` defers an exception thrown to a thread with `throwTo` or
  `killThread` until the thread unmasks or blocks, and `uninterruptibleMask`
  until it unmasks, as in GHC. `throwTo` waits until the exception is
  delivered, and a forked thread starts in its parent's masking state (#75).

- `mask $ \restore -> body` runs its body, `restore` runs its action, and an
  exception thrown inside `restore` reaches the caller. Under the default IO
  model the body never ran, so `forkFinally` and anything else built on
  `mask` did not work (#91).

- A runtime panic, including one on the thread that runs `main`, is reported
  as one line, `internal error: <message>`, with a request to report it, and
  status 1, instead of a Rust panic message and an abort (#99).
- The type checker rejects programs it accepted before (#97):
  - Distinct numeric types do not unify: `Int` with `Integer`, `Float` with
    `Double` or `Rational`, and some unrelated names (`Int` with `Handle`).
  - `show`, `==` or `compare` at a type this module declares with no
    instance (`print A` without `deriving Show`), and `fromIntegral` at a
    `Double`.
  - Ill-kinded types: `f :: Maybe -> Int`, `Int Int`, `data W = W (Maybe
    Maybe)`, a synonym used without its argument, `instance C Maybe` for a
    class of `*`. Kinds are inferred, so a type the checker does not know
    never causes an error.
  - A definition less polymorphic than its signature (`g :: a -> a; g x =
    True`). Every signature's `a` was one shared variable, so checking one
    definition could fix another's type.
  - A numeric literal used as a list, tuple, function or `IO` action
    (`head 1`, `x <- 3`).
  - An instance method whose body has the wrong type, a method the class
    does not declare, and a method of a class declared in the module used at
    a type with no instance.
- Comparing values of a newtype that derives `Ord` failed to compile.
- A hand-written instance for a type with parameters (`instance Show a =>
  Show (C a)`) was never selected: `show` printed an address and `==` was
  `False`. A method at a field of the parameter's type still has no
  dictionary (#96).
- `mask`'s `restore` is polymorphic (`forall a. IO a -> IO a`), and
  `showFFloat` takes any floating type, as in base.

## [0.2.29] - 2026-11-08

Threads take turns fairly, reading stdin no longer stops other threads, deep
evaluation no longer crashes on a small stack, and four wrong results from
polymorphic code are fixed.

### Fixed

- A thread that never blocks no longer starves the others: a thread is
  preempted at an IO step once it has run for 20 ms, and an exception thrown
  to it reaches it there. Pure code is still not preempted (#75).
- Reading stdin lets other threads run while it waits: `getLine`, `getChar`,
  `getContents`, `isEOF` and their `h` forms, `Data.Text.IO.getLine`,
  `getContents`, `hGetLine` and `hGetContents`, and lazy
  `ByteString.hGetContents` (#75).
- A long chain of unevaluated thunks no longer crashes the program: `main`
  runs on a thread with a 1 GiB stack (reserved, not committed). A program
  that still runs out of stack prints `prog: stack overflow` and exits with
  status 2, as in GHC, instead of a bare segfault (#82).
- A polymorphic recursive fold such as `foldT f z (Node l x r) = foldT f (f x
  (foldT f z r)) l` returns the right value at `Int` and `Double`. The inner
  call was passed to `f` as a thunk, which was then read as a number, so
  `foldT (+) 0 tree` printed an address (#64).
- `foldr` called directly on a type with only a derived `Foldable` instance
  works. Held in a variable, the container was folded as a list, which forced
  its raw elements and crashed, and an `Int` result printed as an address
  (#87).
- `print` of a `String` that a polymorphic function returns (`print (pick True
  "yes" "no")`) prints the string. It printed an address (#86).

### Known issues

- Pure code is not preempted, and `mask` does not defer an exception thrown
  to another thread (#75).
- With `BHC_IO_MODEL=eager`, a recursive `Monad m =>` function at `IO` prints
  an address (#65).

## [0.2.28] - 2026-11-07

`throwTo` works, `killThread` runs the killed thread's handlers, and `quot`,
`rem`, `quotRem`, `divMod`, `gcd` and `lcm` work at `Integer`.

### Added

- `throwTo`, which aborted at run time, raises its exception in the other
  thread (#75).

### Fixed

- `killThread` runs the killed thread's `finally`, `bracket` and `catch`
  handlers. It used to drop the thread without them. An uncaught
  `ThreadKilled` ends a forked thread without a message, and the main thread
  with status 1, as in GHC (#75).
- `quot`, `rem`, `quotRem`, `divMod`, `gcd` and `lcm` work at `Integer`. Their types
  were pinned to `Int`, so a negated literal operand under `quot` or `rem` crashed
  `print`, `gcd` and `lcm` on `Integer`s crashed, and `quotRem`/`divMod` on
  `Integer`s crashed (#78).

### Known issues

- A polymorphic recursive fold that returns an accumulator used at an unboxed
  type (`foldT (+) 0 tree`) prints an address (#64).
- With `BHC_IO_MODEL=eager`, a recursive `Monad m =>` function at `IO` prints an
  address (#65).
- Threads take turns, so one that never blocks starves the others, and a blocking
  read such as `getLine` stops every thread. `mask` does not defer an exception
  thrown to a thread (#75).

## [0.2.27] - 2026-11-06

A correctness release. `div` and `mod` on negative `Int`s gave wrong answers, and
division by zero gave a garbage number; both are fixed, and runtime errors in pure
code are now exceptions that `try` and `catch` can see.

### Fixed

- `div` and `mod` round toward negative infinity. They truncated, so
  ``(-7) `div` 2`` was -3 and ``(-7) `mod` 2`` was -1. At `Integer`, `quot` and `rem`
  truncate, where they rounded down.
- Division by zero throws `divide by zero`, as an `ArithException` that `try` and
  `catch` can see and `show` can print. At `Int` it gave a garbage number and
  carried on.
- `head`, `tail`, `last`, `init`, `!!`, `fromJust` and `undefined` throw an exception
  that `try` and `catch` can see, where they aborted the program (#76).
- `x % y` at `Integer` reads its operands, where it read their addresses, and a
  zero denominator throws `Ratio has zero denominator`.
- The `ErrorCall` constructor works, where it aborted as a stub.

### Known issues

- A negated literal under `quot` or `rem` in a tuple annotated `Integer` crashes
  `print` (#78).
- A polymorphic recursive fold that returns an accumulator used at an unboxed
  type (`foldT (+) 0 tree`) prints an address (#64).
- With `BHC_IO_MODEL=eager`, a recursive `Monad m =>` function at `IO` prints an
  address (#65).
- Threads take turns, so one that never blocks starves the others; `killThread`
  does not run handlers, and `throwTo` still aborts (#75).

## [0.2.26] - 2026-11-05

Native code now uses the closure IO model by default, so monad transformers are
ordinary Haskell and native output matches GHC across the differential suite.
`Control.Concurrent` runs for the first time, and `try` and exception `show` now
work.

### Added

- `Control.Concurrent` runs on native code: `forkIO`, `killThread`,
  `threadDelay`, `myThreadId`, `MVar` and `Chan` operations. Threads take turns:
  one runs until it blocks, sleeps or ends, so a thread that never blocks starves
  the others. When every thread is blocked, the program reports `thread blocked
  indefinitely in an MVar operation` and exits with status 1. `killThread` does
  not run the killed thread's `finally` handlers, and `throwTo` still aborts. The
  eager IO model and WebAssembly still warn at compile time and abort at run
  time (#38).

### Changed

- The closure IO model is now the default for native code: `IO` is an ordinary
  action closure and monad transformers are the Haskell library in
  `stdlib/bhc-transformers`, embedded in the compiler so an installed `bhc`
  finds them. Against GHC on the differential suite, all 385 comparable
  fixtures now agree, with no known failures, and transformer stacks such as
  `lift get` through `ReaderT` and `runExcept` work (#37). IO-heavy loops run slower (one
  measured loop went from 3.7 s to 6.6 s); pure and list code does not change.
  WebAssembly stays on the eager model, and `BHC_IO_MODEL=eager` selects the old
  path on native. The eager transformer code will be removed in a later release.
- A program whose `main` is plainly not an `IO` action (`main = 42`) is a compile
  error, where the closure model would crash at run time. The interpreter and
  playground still evaluate such a `main` and show its value.

### Fixed

- `try` catches. It was the identity, so the exception stayed pending and the
  result was `Right`; it now returns `Left` for the exception type it is used at,
  when that type is known (#70).
- `show` and `print` of an `IOException`, `ErrorCall` or `SomeException` print its
  text, where they printed an address, and `userError` shows as `user error (…)`.
  An uncaught exception reports `program: message` (#72).
- `evaluate`, `bracket_`, `>=>`, `<=<` and `<$` at builtin functors work, where they
  aborted with `stub: … not implemented`. `>=>` and `<=<` also have their fixity,
  `infixr 1` (#71).
- The results of `zipWithM` and `filterM` print as lists, where they printed an
  address (#73), and `print ()` prints `()`, where it printed an empty line.
- `forever` runs its body under the closure IO model, and a thrown exception ends
  it.
- Under the closure IO model, a thrown exception stops the rest of a `do` block:
  an action after the throw, such as `writeIORef`, no longer runs.
- `bhc check` finds the transformer library modules a program imports.
- WebAssembly: `IO` functions used as values run. `m >>= k` with a
  continuation that is not a lambda (`>>= print`) applies it; `print`,
  `putStrLn`, `putStr`, `return` and `pure` can be passed as functions; and
  an inlined function parameter bound to a top-level function is called.
  A traversal over a derived `Traversable` is correct under `--target=wasi`
  again (#68).

### Known issues

- Runtime errors in pure code (`div` by zero, `head []`) abort instead of throwing
  an exception that `try` or `catch` can see (#76).
- A polymorphic recursive fold that returns an accumulator used at an unboxed
  type (`foldT (+) 0 tree`) prints an address (#64).
- With `BHC_IO_MODEL=eager`, a recursive `Monad m =>` function at `IO` prints an
  address (#65).
- Threads take turns, so one that never blocks starves the others; `killThread`
  does not run handlers, and `throwTo` still aborts (#75).

## [0.2.25] - 2026-11-03

Type classes over containers and numbers: `Foldable`/`Traversable` for user
types (derived and hand-written), the list `Applicative`, traversals at a
monad that is a type variable, and class-polymorphic functions at `Integer`,
`Double` and `String`, including ones imported from another module.

### Added

- Class-polymorphic functions (`sq :: Num a => a -> a`, `Show a =>`, `Ord a
  =>`, …) get a specialized copy at each representation-sensitive type they
  are used at (`Integer`, `Double`, `Float`, `Rational`, `Text`, `String`,
  lists): top-level, `let`/`where`-bound, and imported from another module at
  the numeric types. They used machine-int arithmetic at every type (#57).
- Hand-written `Traversable` instances: `traverse` is checked at
  `Applicative f => (a -> f b) -> T a -> f (T b)` and every traversal of the
  type runs the instance, at `Maybe`, `IO`, lists and a variable monad.
  Closure IO model (`BHC_IO_MODEL=closure`) only (#66).
- Using an unimplemented concurrency primitive (`forkIO`, `MVar`, `Chan`
  operations) is a compile-time warning; they still abort at run time (#38).

### Fixed

- `Foldable` for user types: `sum`, `product`, `length`, `null`, `maximum`,
  `minimum`, `elem`, `any`, `all`, `toList`, `mapM_` and `forM_` work over
  derived, hand-written and newtype `Foldable` instances and `Maybe`; derived
  `foldr` recurses into nested fields and folds through a newtype's
  container field; a hand-written recursive `foldr` dispatches to its
  instance instead of walking the value as a list (#63, #66).
- Traversals: derived `traverse` over recursive and nested fields at any
  applicative (#53); `traverse`/`mapM`/`for` inside a `Monad m =>` function
  take `>>=`/`pure` from the dictionary instead of segfaulting (#63);
  `mapM_` runs every action (#63).
- The list `Applicative`: `<*>`, `liftA2`/`liftM2` at `Maybe`, `Either` and
  lists, `map` over functions of several arguments, and `for` at `IO` (#63).
  A recursive `Applicative f =>` function at lists no longer segfaults (#66).
- `Integer`: `let` in a list comprehension, operator chains under an
  annotation (`2 ^ 64 + 5 :: Integer`) and literals beyond 64 bits (#57).
- The closure IO model generalizes local functions over `Num`/`Eq`/`Ord`/
  `Show` variables, and runs a thunked action passed to a dictionary's `>>=`
  (#57, #63).
- `Data.Monoid`/`Data.Semigroup`: names from the bundled modules shadow the
  builtin stubs, and `Endo` is real (#60).
- WebAssembly: `getArgs`/`getProgName` read WASI argv, an unsupported
  `foreign import` is a compile error instead of returning 0, and `[String]`
  shows quoted (#41).

### Known issues

- A polymorphic recursive fold that returns an accumulator used at an
  unboxed type (`foldT (+) 0 tree`) prints an address (#64); in the default
  IO model, a recursive `Monad m =>` function at `IO` does too (#65).
- WebAssembly: an `IO` function passed as an argument does not run, so a
  traversal over a derived `Traversable` is wrong under `--target=wasi`
  (#68).

## [0.2.24] - 2026-10-31

A correctness release: around fifty issue fixes in laziness, `Integer`,
containers, derived `Show`, the type checker, `bhc run` and the WebAssembly
backend, each with an end-to-end fixture.

### Added

- `Data.Monoid` and `Data.Semigroup` are real modules, bundled with the
  compiler as Haskell source and compiled with the program: `Sum`, `Product`,
  `All`, `Any`, `Dual`, `Min`, `Max` and both modules' `First`/`Last`, with
  their `Semigroup`/`Monoid` instances (#52). `DerivingVia` through them works
  (#35). `Endo` is still a stub (#60).

### Changed

- `bhc run FILE [ARGS...]` compiles the program natively to a temporary
  executable, runs it with `ARGS` and exits with its exit code, instead of
  evaluating it in the Core interpreter (#44).

### Fixed

- Laziness: corecursive lists and `iterate`/`repeat`/`cycle` are lazy (#28);
  `map`, `filter`, `concatMap`, `zipWith` and `zip` work over infinite lists
  (#54); `[n ..]` and `[a, b ..]` at `Int` are lazy instead of capped at 10000
  elements (#58).
- `Integer`:
  - ranges build bignums, and `Integer` elements show, compare and test
    parity by value (#51);
  - literals beyond 64 bits parse;
  - literal patterns match by value;
  - `negate`/`abs`/`signum` work at `Integer`;
  - an annotation fixes the type of a whole operator chain
    (`2 ^ 64 + 5 :: Integer`), and a list-comprehension `let` takes its
    generator's type (#57).
- Containers:
  - `Data.Map`/`Data.Set` order boxed keys by content, and a stored `0` is
    found (#25);
  - `show`/`print` of a `Map` or `Set` renders `fromList [...]` (#55);
  - `Data.IntMap`/`Data.IntSet` builtins have real types (#56).
- Derived `Show`:
  - fields whose type is a type parameter show at their types: `D True`, not
    an address (#59);
  - newtypes use record syntax;
  - a type imported from another module shows with its derived instance;
  - `deriving Show via T` shows the value as a `T` (#35).
- Type checker:
  - GADTs indexed at several types (#33);
  - associated type families at a literal (#34);
  - a user class method named like a builtin one (`empty`) (#34);
  - instance type variables no longer leak between instances, which made
    `Dual`'s `<>` loop (#60);
  - defaulting never overwrites an already-known type;
  - an integer literal pattern at `Double` matches as a float.
- `zip3`/`zipWith3`/`unzip3` have their real types.
- `fmap`/`<$>` passed as a value at `Maybe`/`Either` (#25).
- WebAssembly:
  - `appendFile` reaches the host file;
  - computed `writeFile` contents are written whole;
  - `++` keeps a literal operand beside a computed string (#40).

- Derived `Show` parenthesizes a field that is a constructor application or
  a negative number, as GHC's `showsPrec 11` does: `Node Leaf 3 (Node Leaf 4
  Leaf)`, `P (-1) 2`.
- `UnboxedTuples`: `(# a, b #)` types, expressions and patterns are accepted
  and treated as ordinary tuples, `(# x #)` as `x` and `(# #)` as `()` (#36).
  `(#` and `#)` are only unboxed-tuple brackets next to whitespace, so an
  operator section like `(#)` still lexes as before.
- A parse error is a compile error (#4, #36). The parser recovered by
  dropping what it could not parse, so `this is not haskell {{{` passed
  `bhc check` and a module could compile with declarations missing;
  `BHC_LENIENT_PARSE=1` restores that behaviour. To get there, constructs the
  parser silently dropped in 19 pandoc modules are now parsed: pattern
  synonym signatures and explicitly bidirectional synonyms, pragmas at the end
  of a module, before `module` and after a doc comment, tuple sections after
  an infix expression (`(p </> fp,)`), infix definitions with a wildcard or
  literal left operand, operator variables as parameters (`(><)`), `let … in`
  as a `do` statement, `then`/`else`/case guards at the column of a `do`
  block's statements, Haddock comments inside type signatures, qualified
  class names in instance contexts, the tuple type constructor `(,)`,
  decimal/octal/control/named character escapes (`'\026'`, `'\DEL'`), and
  string gaps (`\&` left a NUL character in the string).
  `BHC_DUMP_TOKENS=1` prints the token stream, layout tokens included.
- `traverse` over a derived `Traversable` type at `Maybe` or `Either` works
  (`traverse Just (Pair 1 2)` is `Just (Pair 1 2)`; it was `Nothing` or
  `Just 0`), and `traverse`/`for` are typed `(a -> f b) -> t a -> f (t b)`
  so the result's element type is known (#32). Recursive and nested fields
  still use the generic traversal.
- `deriving (Semigroup, Monoid) via V` on a newtype takes `V`'s instance
  methods; it derived an empty instance whose methods were error stubs
  (#35). The via type needs a real instance: `Data.Monoid`'s `Sum`,
  `Product` and friends are not implemented yet.
- `bhc run` (the interpreter): `fst`/`snd` force the component they return,
  floating literals are `Double` unless typed `Float`, and floating values
  show as Haskell does (`5.0`, `1.0e-3`). A Double computation through
  `fst` failed with `expected Num, got <thunk>` (#17).
- Derived `Show` uses record syntax for record constructors:
  `P {name = "Ada", age = 36}`, not `P "Ada" 36` (#49).
- Derived `Functor` maps through recursive and nested fields: `fmap` on
  `Node (Tree a) a (Tree a)` or `Rose a [Rose a]` applied `f` to whole
  subtrees and crashed; it now recurses, and maps inside `[a]`/`Maybe a`.
- `print` of a derived-`Show` value returned by a call
  (`print (fmap (+1) (Pair 1 2))`) shows it; it printed an address (#32).
- `fmap`/`<$>` at `Either` and `<*>` at `Maybe` and `Either` work
  (`(+) <$> Just 1 <*> Just 2`, `fmap (+1) (Right 1)`); they ran the IO
  path, crashing or returning `Just 0`/`Right 0` (#23).
- `sum`, `product`, `foldl`/`foldr` and lambdas over `Integer` and `Double`
  lists compute in bignums and doubles (#18, #22). The type checker tied a
  fold's element type to nothing, so it defaulted to `Int`; `sum`/`product`
  and operators passed as values (`foldr (+)`) did machine-int arithmetic;
  `sum [1, 2, 3 :: Integer]` crashed. `[1 .. 3] :: [Double]` is a list of
  Doubles, and a `Double` inside a list shows as `1.0`, not `1`. Ranges at
  `Integer` are still built from machine ints.
- `readLn` works in native code (it had no implementation and returned an
  address): it reads a line and parses it at the type it is used at, as an
  `Int` when that type is left open.
- `show`/`print` of tuples with 3 or more components, of tuples built inside
  a lambda (`map (\x -> (x, True)) xs`), of `Char` results (`chr 66`,
  `maximum "hello"`, `mapM_ print "hi"`) and of negative numbers under a
  constructor (`Just (-3)`) match GHC; they printed numbers, addresses, or
  crashed (#24). An `Ordering` returned by a class method no longer prints
  as an empty line.
- `show` passed as a function (`map show [True, False]`) shows each element at
  its type; it showed every element as an `Int`, printing addresses.
- `show` on strings and characters escapes like Haskell, not Rust: `"it's"`
  rather than `"it\'s"`, non-ASCII as `\233` rather than `\u{e9}`, control
  characters by name (`\DEL`, `\SOH`), with `\&` where needed.
- An instance method defined as a builtin class method (`sh = show`,
  `same = (==)`) works. The builtin `Eq`/`Ord`/`Num`/`Show` instances named
  their methods by DefIds from an old builtin numbering, so their
  dictionaries held other functions (`show` was `++`), and the eta-expanded
  method's arguments had no type to dispatch the builtin on (#30).
- Kind-annotated binders in `data`, `newtype`, `class` and type family heads
  (`data Vec (n :: *) a`, `class C (f :: Type -> Type)`) are parsed; the
  declaration was dropped and its constructors and methods were unbound (#31).
- `getLine` and `getEnv` return a `String` instead of a raw C string, which
  crashed the program as soon as the result was printed (#20, #21).
  `lookupEnv` returns `Nothing`/`Just`, `getEnv` of an unset variable and
  `getLine` at end of input fail with an error instead of a null pointer.
- `read` works at `Double`, `[Int]` and `[Double]` (`read "3.25" :: Double`,
  `read "[1,2,3]" :: [Int]`); it parsed integers only and exited with
  `no parse` (#29).
- `--dump-ir=ast|hir|core|llvm|all` prints that stage to stdout, and
  `--emit llvm-ir` prints the optimized LLVM IR; both were parsed and ignored.
  `--dump-ir=tensor|loop` and unknown `--emit` formats are errors, and
  `--edition`/`-j` warn that they have no effect yet (#43).
- `bhc repl` explains how to get `bhci` when it is not installed next to `bhc`,
  instead of failing with an OS error (#50).
- Piping bhc's output into `head` no longer panics with a broken pipe.
- An import of a module nothing can provide is an error, as in GHC, when no
  import path, package database, interface directory or stdlib path is
  configured; with any of them it stays a warning (#45).
- An import of a module bhc cannot find (not on the search paths, in a
  package database, or among the modules it provides) is reported as a
  warning instead of being ignored silently, and lowering warnings now print
  even when lowering fails, so the missing module shows up next to the
  unbound-name errors it causes (#45).
- `bhc run` no longer prints the program's output twice, and `getArgs` returns
  the arguments after the file name instead of bhc's own command line (#44).
- `--target` accepts the documented short names (`wasi`, `cuda`, `rocm`,
  `riscv64`) and rejects an unknown target with an error. Before,
  `--target=wasi` and typos silently built a native binary for the host (#42).
- Idle runtime worker threads park instead of spinning on `yield_now`. A
  compiled program waiting on stdin used about 8 cores (#39).
- Methods of multi-parameter classes whose result type wraps the class's
  monad (pandoc's `HasQuoteContext st m`) are selected from their dictionary:
  from the one in scope, from an instance whose monad parameter is a variable
  (`instance Monad m => HasQuoteContext ParserState m`), and when the method
  has constraints of its own. Before, the dictionary was passed as an
  ordinary argument and the method reached codegen as a stub.
- Inside an instance whose context constrains the inner monad, `<$>` over the
  instance's own monad no longer takes `fmap` from that inner monad.
- Inside such an instance, a do-block in the instance's own monad binds with
  that monad's `>>=` rather than the inner monad's. pandoc's
  `withQuoteContext` crashed, and with it every smart-quote parse.
- A let-bound alias of a function argument keeps the argument's type, so a
  class-constrained function applied to it gets its dictionary. Two typechecker
  bugs dropped it: let generalization read the environment without the
  current substitution, and a variable bound twice to types of one shape
  (`[c]`, then `[Text]`) kept only the second, losing `c := Text`.
- A multi-clause helper in the `where` of a local function (itself in a
  `where` or `let`) is no longer dropped. pandoc-types' `placeRowSection` called
  its nested `go` as a stub whenever a table was built.
- An under-applied constructor used as a function value (`rowLen . Row "b"`)
  builds a partial application. It used to compile to a call of a
  `stub: Row not implemented` function; pandoc-types' `simpleTable` and table
  normalization hit it.
- An imported constructor keeps its own tag and arity when a `qualified`
  import brings a same-named constructor of another type (pandoc's `Block`'s
  `Table` and Definition's `Cell` next to the HTML writer's
  `qualified AnnotatedTable as Ann`). The qualified one was registered under
  the bare name too, so a table matched `Plain` or no alternative at all, and
  building the other one called a `stub: Cell`. Codegen now also knows each
  constructor as `Type::Con#arity`, the spelling hir-to-core uses for an
  ambiguous name.
- `()` has builtin `Semigroup` and `Monoid` instances. An `RWS` computation
  with a `()` writer (pandoc's `AnnotatedTable`) combined its output through a
  `<>` stub and crashed.
- `asks fst` in a reader whose environment holds a list gets its
  `MonadReader` dictionary. The function argument's single-pass type left the
  environment type open and overrode the occurrence's resolved type, and the
  resolved type spelled the list `[] Int`, which matched no instance head.
- A local function calling a `Monad m =>` helper keeps its monad when `m` is
  an argument of the type (`RS r s m a`) rather than its head; it was
  generalized and the helper ran with no dictionary.
- `x :| xs` compiles to a list cons cell under separate compilation, matching
  how bhc types `NonEmpty a` (as `[a]`). It compiled to a `:|` stub, so
  pandoc's HTML writer crashed on table cells.
- `intersperse` and `intercalate` imported from `Data.List` keep their real
  types. They were typed as fresh variables, so pandoc's `intersperse nl <$>
  mapM …` lost its element type and the `mconcat` of the result ran as a stub.
- A function above its data type's declaration gets that type's real
  constructor tags. Constructors were registered in declaration order, so an
  earlier `case` switched on made-up tags; pandoc's HTML writer crashed on
  every table (`TablePart` is declared below `tablePartToHtml`).
- An explicit `;` separates declarations inside a layout block (`let x = 1;
  y = 2 in …`, a class or instance body). It used to end the enclosing
  declaration, so later bindings lost the function's arguments, and an
  instance written this way inside a lambda was dropped without an error.
- `mapM`, `forM`, `sequence`, `sequence_`, `mapM_` and `forM_` brought in by
  `import Control.Monad` keep their types (the Prelude spellings' schemes), so
  a point-free `fmap sequence . mapM f` runs each traversal in its own monad.
  The inner `sequence` was expanded at the enclosing monad, and pandoc's pipe
  tables lost their rows.
- `Control.Arrow`'s `(***)` and `(&&&)` work at the function arrow (closure IO
  model). Both ran as stubs; pandoc-types' `definitionList` uses `(***)`.
- A `Text` string literal matched against a constructor field inside a local
  function without a signature compares as `Text`. The field binder was
  untyped, so the literal was compared as a list and never matched; pandoc
  never recognized task lists.
- `pi` is in scope (#19).
- `Data.Map.Strict` and `Data.Map.Lazy` (and the `Data.IntMap` variants) reach
  the same container primops as `Data.Map`; their functions ran as "not
  implemented" stubs (#26).
- `Data.List.union` drops the second list's duplicates and elements already
  in the first; it was a plain append (#27).
- With all pandoc extensions enabled, emphasis, links, smart quotes, fenced
  divs, pipe tables, definition lists and task lists render (16 of 21
  extension test inputs now match pandoc).

### Known issues

- A polymorphic `Num a =>` function used at `Integer` does machine-int
  arithmetic (#57), and derived `traverse` over recursive fields or other
  applicatives is wrong (#53). Both need dictionaries for the builtin classes.
- `Data.Monoid.Endo` is a stub (#60).
- `forkIO`/`MVar` abort at run time (#38); `foreign import` and `getArgs` on
  WebAssembly (#41).

## [0.2.23] - 2026-10-22

The pandoc release: pandoc's markdown reader and HTML writer now run end to
end, compiled by BHC as a library under the closure IO model. On a 27-case
markdown matrix (paragraphs, headings, emphasis, links, autolinks, images,
code, bullet/ordered/nested lists, block quotes, rules, quotes, `&`/`<`,
entities) the output matches real pandoc byte for byte, and every pandoc
extension can be enabled without crashing.

### Added

- **Closure IO model** behind `BHC_IO_MODEL=closure`: `IO` is an ordinary
  closure, and the monad transformers (`StateT`, `ReaderT`, `ExceptT`,
  `WriterT`, `Identity`) are compiled as a Haskell library instead of being
  hard-wired into codegen (BRIEF-0005).
- **Monad witness dictionaries:** `Monad`, `Applicative`, `MonadPlus` and
  `Alternative` constraints are dictionary-passed, with builtin dictionaries
  for `Maybe` and lists, so monad-polymorphic code runs at those types.
- **Cross-module monomorphization** of polymorphic-monad functions at concrete
  transformer stacks, via `.bhc` Core-body sidecars.
- Codegen for the transformer stacks pandoc uses, such as `ReaderT` over
  `ExceptT` over `StateT`.
- `MonadFail` as a builtin class: `fail` dispatches to the monad's own
  instance.
- Builtins: `Data.Text.split`, `nubOrd`, `reads` at `Int`, `Data.Default.def`,
  `queryTerminal`, `$>`, nine more `Data.Text` functions, and a
  `Data.Sequence` backed by cons lists.
- Containers compare enum-like keys (every field-less constructor before any
  constructor with fields) by constructor tag, so `Set`/`Map` work with
  derived-`Ord` enumerations.
- A differential test harness against GHC, run in CI.
- Debugging aids: `BHC_DUMP_LLVM`, `BHC_DBG_PAP`, and the pandoc integration
  harness scripts under `tools/pandoc-harness/`.

### Fixed

- **Pattern matching:**
  - A clause whose guards all fail now falls through to the next clause in
    multi-argument functions and in local functions (`where`, `let … in`,
    `do`-block `let`).
  - A `do`-block `let` keeps all of a function's clauses.
  - View patterns and as-patterns over refutable patterns fall through, and
    keep source order.
  - Text literal patterns match when nested in tuples, lists and constructors.
- **Equality and lookup:**
  - `elem`, `notElem` and `lookup` compare by the element or key type's `Eq`
    instead of by address.
  - `==` on `Text` fields of a parametric constructor compares by value.
  - List and tuple equality use the element types.
- **Dictionaries and dispatch:**
  - Constrained values get functional-dependency-completed dictionaries.
  - A method-level dictionary is passed only for real class-method references.
  - Class methods passed as values resolve at their class parameter.
  - Methods inside instance bodies dispatch correctly.
- **Imports and interfaces:**
  - An import whose name shadows a codegen builtin wins over the builtin.
  - Constructors reached through qualified imports keep their interface tags.
  - A builtin-shadowing name stays module-qualified when its module's
    interface is converted again.
- **Laziness:** an argument that can diverge is passed as a thunk, and a
  recursive knot is passed lazily only when it calls the function being
  defined.
- **Values:**
  - `pure`/`return` used as a value at a list or `Maybe` type.
  - `intersperse` separator order.
  - Hexadecimal `digitToInt`/`intToDigit`.
  - `Double` arithmetic and printing.
  - `Integer` conversions and `(^)`.
- **Codegen:**
  - Value-position `>>=`, `>>`, `lift`, `modify`, `put` and `gets` respect the
    transformer stack.
  - Partial applications of builtins.
  - `Map Char` keys.
  - A non-BHC exception no longer crashes the uncaught-exception handler.

### Known issues

- `print` of an inline polymorphic call can print a pointer; bind the value
  first.
- Equality through a polymorphic `Eq a` constraint compares boxed values
  (such as `Text`) by address.
- Generic `many`/`some` for user `Alternative` instances, and
  `Data.Text.splitAt`, are stubs.

## [0.2.22] - 2026-09-02

Earlier releases are recorded as git tags; see the
[releases page](https://github.com/arcanist-sh/bhc/releases).

[Unreleased]: https://github.com/arcanist-sh/bhc/compare/v0.2.36...HEAD
[0.2.36]: https://github.com/arcanist-sh/bhc/compare/v0.2.35...v0.2.36
[0.2.35]: https://github.com/arcanist-sh/bhc/compare/v0.2.34...v0.2.35
[0.2.34]: https://github.com/arcanist-sh/bhc/compare/v0.2.33...v0.2.34
[0.2.33]: https://github.com/arcanist-sh/bhc/compare/v0.2.32...v0.2.33
[0.2.32]: https://github.com/arcanist-sh/bhc/compare/v0.2.31...v0.2.32
[0.2.31]: https://github.com/arcanist-sh/bhc/compare/v0.2.30...v0.2.31
[0.2.30]: https://github.com/arcanist-sh/bhc/compare/v0.2.29...v0.2.30
[0.2.29]: https://github.com/arcanist-sh/bhc/compare/v0.2.28...v0.2.29
[0.2.28]: https://github.com/arcanist-sh/bhc/compare/v0.2.27...v0.2.28
[0.2.27]: https://github.com/arcanist-sh/bhc/compare/v0.2.26...v0.2.27
[0.2.26]: https://github.com/arcanist-sh/bhc/compare/v0.2.25...v0.2.26
[0.2.25]: https://github.com/arcanist-sh/bhc/compare/v0.2.24...v0.2.25
[0.2.24]: https://github.com/arcanist-sh/bhc/compare/v0.2.23...v0.2.24
[0.2.23]: https://github.com/arcanist-sh/bhc/compare/v0.2.22...v0.2.23
[0.2.22]: https://github.com/arcanist-sh/bhc/releases/tag/v0.2.22
