//! Linking object files that `-c` compiled (hx's link step: `bhc A.o Main.o
//! -o prog --package-db …`). bhc accepted only sources, so an hx-built
//! executable could not be linked at all.
//!
//! The objects use the bundled library package (`Data.Bifunctor`), whose
//! objects the link must add, as hx's never include them.

use std::path::Path;
use std::process::Command;

fn bhc(dir: &Path, args: &[&str]) {
    let out = Command::new(env!("CARGO_BIN_EXE_bhc"))
        .current_dir(dir)
        .env_remove("BHC_IO_MODEL")
        .args(args)
        .output()
        .expect("bhc runs");
    assert!(
        out.status.success(),
        "bhc {args:?} failed:\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn objects_compiled_separately_link_into_a_program() {
    let dir = tempfile::tempdir().expect("temp dir");
    let root = dir.path();
    std::fs::write(
        root.join("Lib.hs"),
        concat!(
            "module Lib (tag) where\n",
            "\n",
            "import qualified Data.Bifunctor as Bifunctor\n",
            "\n",
            "tag :: Monad m => Int -> m (Either Int Int)\n",
            "tag n = Bifunctor.first length <$> return (check n)\n",
            "  where\n",
            "    check k = if k > 0 then Right k else Left \"negative\"\n",
        ),
    )
    .expect("write Lib.hs");
    std::fs::write(
        root.join("Main.hs"),
        concat!(
            "module Main where\n",
            "\n",
            "import Lib (tag)\n",
            "\n",
            "main :: IO ()\n",
            "main = do\n",
            "  tag 5 >>= print\n",
            "  tag (-1) >>= print\n",
        ),
    )
    .expect("write Main.hs");
    std::fs::create_dir(root.join("o")).expect("odir");
    bhc(root, &["-c", "Lib.hs", "--odir", "o", "--hidir", "o"]);
    bhc(
        root,
        &[
            "-c",
            "Main.hs",
            "--odir",
            "o",
            "--hidir",
            "o",
            "--package-db",
            "o",
        ],
    );
    bhc(
        root,
        &["o/Lib.o", "o/Main.o", "-o", "prog", "--package-db", "o"],
    );
    let run = Command::new(root.join("prog")).output().expect("prog runs");
    assert!(run.status.success(), "prog failed: {run:?}");
    assert_eq!(String::from_utf8_lossy(&run.stdout), "Right 5\nLeft 8\n");
}

/// An existential constructor imported through an interface (vector's use
/// of vector-stream's `data Stream m a = forall s. Stream (s -> m (Step s
/// a)) s`): each use has its own state type. The state was one variable for
/// the whole importing module, so two streams over different states could
/// not both be built.
#[test]
fn imported_existential_constructor_has_a_state_per_use() {
    let dir = tempfile::tempdir().expect("temp dir");
    let root = dir.path();
    std::fs::write(
        root.join("Stream.hs"),
        concat!(
            "{-# LANGUAGE ExistentialQuantification #-}\n",
            "module Stream (Stream (..), Step (..)) where\n",
            "\n",
            "data Step s a = Yield a s | Skip s | Done\n",
            "\n",
            "data Stream a = forall s. Stream (s -> Step s a) s\n",
        ),
    )
    .expect("write Stream.hs");
    std::fs::write(
        root.join("Main.hs"),
        concat!(
            "module Main where\n",
            "\n",
            "import Stream\n",
            "\n",
            "data Pair a = Pair (Stream a) (Stream a)\n",
            "\n",
            "fromList :: [a] -> Stream a\n",
            "fromList xs = Stream next xs\n",
            "  where\n",
            "    next [] = Done\n",
            "    next (y : ys) = Yield y ys\n",
            "\n",
            "-- Two streams over different states, one wrapping the other's.\n",
            "both :: [Int] -> Pair Int\n",
            "both xs = case fromList xs of\n",
            "  Stream step t -> Pair (Stream (wrap step) (Left t)) (Stream step t)\n",
            "  where\n",
            "    wrap step (Left s) = case step s of\n",
            "      Yield x s' -> Yield (x * 10) (Right s')\n",
            "      Skip s' -> Skip (Left s')\n",
            "      Done -> Done\n",
            "    wrap _ (Right s) = Skip (Left s)\n",
            "\n",
            "drain :: Stream a -> [a]\n",
            "drain (Stream step s0) = go s0\n",
            "  where\n",
            "    go s = case step s of\n",
            "      Yield x s' -> x : go s'\n",
            "      Skip s' -> go s'\n",
            "      Done -> []\n",
            "\n",
            "main :: IO ()\n",
            "main = case both [1, 2, 3] of\n",
            "  Pair a b -> print (drain a, drain b)\n",
        ),
    )
    .expect("write Main.hs");
    std::fs::create_dir(root.join("o")).expect("odir");
    bhc(root, &["-c", "Stream.hs", "--odir", "o", "--hidir", "o"]);
    bhc(
        root,
        &[
            "-c",
            "Main.hs",
            "--odir",
            "o",
            "--hidir",
            "o",
            "--package-db",
            "o",
        ],
    );
    bhc(
        root,
        &["o/Stream.o", "o/Main.o", "-o", "prog", "--package-db", "o"],
    );
    let run = Command::new(root.join("prog")).output().expect("prog runs");
    assert!(run.status.success(), "prog failed: {run:?}");
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "([10,20,30],[1,2,3])\n"
    );
}

/// A synonym for an imported type of its own name, `type Bundle = M.Bundle
/// Id` (vector's Data.Vector.Fusion.Bundle), used through the synonym and,
/// qualified, as the imported type, in its module and in importers. Type
/// names are bare, so the synonym's expansion read as the synonym again
/// grew `Bundle Id Id …` until the stack overflowed.
#[test]
fn self_referential_synonym_across_modules() {
    let dir = tempfile::tempdir().expect("temp dir");
    let root = dir.path();
    std::fs::write(
        root.join("M.hs"),
        concat!(
            "module M (Bundle (..), Id (..), fromList, size) where\n",
            "\n",
            "newtype Id a = Id a\n",
            "\n",
            "data Bundle m v a = Bundle [a] Int\n",
            "\n",
            "fromList :: [a] -> Bundle m v a\n",
            "fromList xs = Bundle xs (length xs)\n",
            "\n",
            "size :: Bundle m v a -> Int\n",
            "size (Bundle _ n) = n\n",
        ),
    )
    .expect("write M.hs");
    std::fs::write(
        root.join("N.hs"),
        concat!(
            "module N (Bundle, fromList, size) where\n",
            "\n",
            "import M (Id (..))\n",
            "import qualified M\n",
            "\n",
            "type Bundle = M.Bundle Id\n",
            "\n",
            "fromList :: [a] -> Bundle v a\n",
            "fromList = M.fromList\n",
            "\n",
            "size :: Bundle v a -> Int\n",
            "size = M.size\n",
        ),
    )
    .expect("write N.hs");
    std::fs::write(
        root.join("P.hs"),
        concat!(
            "module P (count, both) where\n",
            "\n",
            "import N (Bundle)\n",
            "import qualified N\n",
            "import qualified M as MB\n",
            "\n",
            "-- The synonym, and the data type through another qualifier.\n",
            "count :: Bundle v a -> Int\n",
            "count = N.size\n",
            "\n",
            "both :: MB.Bundle m v a -> Int\n",
            "both = MB.size\n",
        ),
    )
    .expect("write P.hs");
    std::fs::write(
        root.join("Main.hs"),
        concat!(
            "module Main where\n",
            "\n",
            "import qualified N\n",
            "import qualified M\n",
            "import P (count, both)\n",
            "\n",
            "main :: IO ()\n",
            "main = do\n",
            "  print (N.size (N.fromList \"abc\" :: N.Bundle [] Char))\n",
            "  print (count (N.fromList \"abcd\"))\n",
            "  print (both (M.fromList \"ab\" :: M.Bundle Maybe [] Char))\n",
        ),
    )
    .expect("write Main.hs");
    std::fs::create_dir(root.join("o")).expect("odir");
    bhc(
        root,
        &[
            "-c",
            "M.hs",
            "--odir",
            "o",
            "--hidir",
            "o",
            "--package-db",
            "o",
        ],
    );
    bhc(
        root,
        &[
            "-c",
            "N.hs",
            "--odir",
            "o",
            "--hidir",
            "o",
            "--package-db",
            "o",
        ],
    );
    bhc(
        root,
        &[
            "-c",
            "P.hs",
            "--odir",
            "o",
            "--hidir",
            "o",
            "--package-db",
            "o",
        ],
    );
    bhc(
        root,
        &[
            "-c",
            "Main.hs",
            "--odir",
            "o",
            "--hidir",
            "o",
            "--package-db",
            "o",
        ],
    );
    bhc(
        root,
        &[
            "o/M.o",
            "o/N.o",
            "o/P.o",
            "o/Main.o",
            "-o",
            "prog",
            "--package-db",
            "o",
        ],
    );
    let run = Command::new(root.join("prog")).output().expect("prog runs");
    assert!(run.status.success(), "prog failed: {run:?}");
    assert_eq!(String::from_utf8_lossy(&run.stdout), "3\n4\n2\n");
}

/// A synonym re-exported by another module and used qualified through it
/// (pandoc's `B.Attr`, Text.Pandoc.Builder's re-export of Definition's
/// `Attr`) is the synonym and expands: only a synonym for a type of its own
/// name keeps a qualified use apart.
#[test]
fn reexported_synonym_used_qualified_expands() {
    let dir = tempfile::tempdir().expect("temp dir");
    let root = dir.path();
    std::fs::write(
        root.join("Def.hs"),
        concat!(
            "module Def (Tag, nullTag) where\n",
            "type Tag = (String, [String])\n",
            "nullTag :: Tag\n",
            "nullTag = (\"\", [])\n",
        ),
    )
    .expect("write Def.hs");
    std::fs::write(
        root.join("Bld.hs"),
        concat!(
            "module Bld (Tag, nullTag, ident) where\n",
            "import Def\n",
            "ident :: Tag -> String\n",
            "ident (i, _) = i\n",
        ),
    )
    .expect("write Bld.hs");
    std::fs::write(
        root.join("Main.hs"),
        concat!(
            "module Main where\n",
            "import qualified Bld as B\n",
            "data Box = Box B.Tag Int\n",
            "name :: Box -> String\n",
            "name (Box (i, cs) n) = i ++ show (length cs + n)\n",
            "main :: IO ()\n",
            "main = putStrLn (name (Box (\"x\", [\"a\", \"b\"]) 1)) >> putStrLn (B.ident B.nullTag ++ \"|\")\n",
        ),
    )
    .expect("write Main.hs");
    std::fs::create_dir(root.join("o")).expect("odir");
    bhc(
        root,
        &[
            "-c",
            "Def.hs",
            "--odir",
            "o",
            "--hidir",
            "o",
            "--package-db",
            "o",
        ],
    );
    bhc(
        root,
        &[
            "-c",
            "Bld.hs",
            "--odir",
            "o",
            "--hidir",
            "o",
            "--package-db",
            "o",
        ],
    );
    bhc(
        root,
        &[
            "-c",
            "Main.hs",
            "--odir",
            "o",
            "--hidir",
            "o",
            "--package-db",
            "o",
        ],
    );
    bhc(
        root,
        &[
            "o/Def.o",
            "o/Bld.o",
            "o/Main.o",
            "-o",
            "prog",
            "--package-db",
            "o",
        ],
    );
    let run = Command::new(root.join("prog")).output().expect("prog runs");
    assert!(run.status.success(), "prog failed: {run:?}");
    assert_eq!(String::from_utf8_lossy(&run.stdout), "x3\n|\n");
}

/// Class-polymorphic numeric functions of a separately compiled module, at
/// `Integer`, `Int` and `Double`: a copy made in the importing module takes
/// its types from the library's saved checker types. Arithmetic at the result
/// type, two type variables, and a recursive local helper went wrong.
#[test]
fn imported_numeric_functions_at_several_types() {
    let dir = tempfile::tempdir().expect("temp dir");
    let root = dir.path();
    std::fs::write(
        root.join("NumLib.hs"),
        concat!(
            "module NumLib where\n",
            "\n",
            "plus :: Integral i => i -> Int\n",
            "plus n = fromIntegral n + 1\n",
            "\n",
            "dbl :: Integral i => i -> Double\n",
            "dbl n = fromIntegral n\n",
            "\n",
            "conv :: (Integral a, Num b) => a -> b\n",
            "conv x = fromIntegral x * 2\n",
            "\n",
            "pw :: Num a => a -> Int -> a\n",
            "pw b k = go b k\n",
            "  where\n",
            "    go c j = if j == 0 then 1 else c * go c (j - 1)\n",
        ),
    )
    .expect("write NumLib.hs");
    std::fs::write(
        root.join("Main.hs"),
        concat!(
            "module Main where\n",
            "\n",
            "import NumLib\n",
            "\n",
            "main :: IO ()\n",
            "main = do\n",
            "  print (plus (5 :: Integer), plus (5 :: Int))\n",
            "  print (dbl (5 :: Int), dbl (5 :: Integer))\n",
            "  print (conv (5 :: Integer) :: Int, conv (5 :: Int) :: Double)\n",
            "  print (pw (2 :: Integer) 70, pw (1.5 :: Double) 2)\n",
        ),
    )
    .expect("write Main.hs");
    std::fs::create_dir(root.join("o")).expect("odir");
    let dirs = ["--odir", "o", "--hidir", "o", "--package-db", "o"];
    bhc(root, &[&["-c", "NumLib.hs"], &dirs[..]].concat());
    bhc(root, &[&["-c", "Main.hs"], &dirs[..]].concat());
    bhc(
        root,
        &["o/NumLib.o", "o/Main.o", "-o", "prog", "--package-db", "o"],
    );
    let run = Command::new(root.join("prog")).output().expect("prog runs");
    assert!(run.status.success(), "prog failed: {run:?}");
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "(6,6)\n(5.0,5.0)\n(10,10.0)\n(1180591620717411303424,2.25)\n"
    );
}

/// Derived instances of types from a separately compiled module. The
/// interface did not list the derived `show`s, so `print` of such a value
/// printed its payload or a blank line.
#[test]
fn imported_derived_instances() {
    let dir = tempfile::tempdir().expect("temp dir");
    let root = dir.path();
    std::fs::write(
        root.join("Lib.hs"),
        concat!(
            "{-# LANGUAGE GeneralizedNewtypeDeriving #-}\n",
            "module Lib where\n",
            "\n",
            "newtype W a = W a deriving Show\n",
            "newtype I = I Int deriving (Show, Eq, Ord)\n",
            "newtype R = R { unR :: Int } deriving Show\n",
            "newtype N = N Int deriving (Show, Eq, Ord, Num)\n",
            "data D a = D a deriving Show\n",
            "data E = E1 [Int] | E2 { ea :: String, eb :: Int } deriving (Show, Eq, Ord)\n",
            "data C = C1 | C2 | C3 deriving (Show, Eq, Ord, Enum, Bounded)\n",
        ),
    )
    .expect("write Lib.hs");
    std::fs::write(
        root.join("Main.hs"),
        concat!(
            "module Main where\n",
            "\n",
            "import Lib\n",
            "\n",
            "main :: IO ()\n",
            "main = do\n",
            "  print (W (7 :: Int), W 'c', W (1.5 :: Double))\n",
            "  print (I 3)\n",
            "  print (Just (I 3), [R 4])\n",
            "  print (D (5 :: Int))\n",
            "  print (E1 [1, 2], E2 {ea = \"x\", eb = -3})\n",
            "  print (I 3 == I 3, compare (I 1) (I 2), E1 [2] < E2 \"\" 0)\n",
            "  print ([minBound .. maxBound :: C], C1 < C2)\n",
            "  print (fromEnum C3, succ C1, E1 [1] == E1 [1])\n",
            "  print (clamp 5 (N 9), clamp 5 (N (-3)))\n",
            "\n",
            "clamp :: Int -> N -> N\n",
            "clamp hi n = max 0 $ min (N hi) n\n",
        ),
    )
    .expect("write Main.hs");
    std::fs::create_dir(root.join("o")).expect("odir");
    let dirs = ["--odir", "o", "--hidir", "o", "--package-db", "o"];
    bhc(root, &[&["-c", "Lib.hs"], &dirs[..]].concat());
    bhc(root, &[&["-c", "Main.hs"], &dirs[..]].concat());
    bhc(
        root,
        &["o/Lib.o", "o/Main.o", "-o", "prog", "--package-db", "o"],
    );
    let run = Command::new(root.join("prog")).output().expect("prog runs");
    assert!(run.status.success(), "prog failed: {run:?}");
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        concat!(
            "(W 7,W 'c',W 1.5)\n",
            "I 3\n",
            "(Just (I 3),[R {unR = 4}])\n",
            "D 5\n",
            "(E1 [1,2],E2 {ea = \"x\", eb = -3})\n",
            "(True,LT,True)\n",
            "([C1,C2,C3],True)\n",
            "(2,C2,True)\n",
            "(N 5,N 0)\n",
        )
    );
}

/// A `KnownNat` superclass over an associated type, and `@g` in an instance
/// of an imported class, compiled module by module (random's `SeedGen` and
/// `instance SeedGen g => Uniform (Seed g)`). The superclass slot of an
/// imported instance was a placeholder; the family's `16` did not survive
/// the interface; and `seedSize @g` in the instance took the `g` every
/// signature of the module shares, binding it, so `Size g` in `seedSize`
/// no longer reduced.
#[test]
fn known_nat_superclass_and_scoped_type_application_across_modules() {
    let dir = tempfile::tempdir().expect("temp dir");
    let root = dir.path();
    std::fs::write(
        root.join("Cls.hs"),
        concat!(
            "module Cls (Uniform (..)) where\n",
            "\n",
            "class Uniform a where\n",
            "  uniformM :: Monad m => g -> m a\n",
        ),
    )
    .expect("write Cls.hs");
    std::fs::write(
        root.join("Gen.hs"),
        concat!(
            "{-# LANGUAGE AllowAmbiguousTypes, DataKinds, ScopedTypeVariables #-}\n",
            "{-# LANGUAGE TypeApplications, TypeFamilies, UndecidableInstances #-}\n",
            "module Gen (Gen (..), Seed (..), seedSize, genName) where\n",
            "\n",
            "import Cls (Uniform (..))\n",
            "import Data.Kind (Type)\n",
            "import Data.Typeable (Proxy (..), Typeable, typeOf)\n",
            "import GHC.TypeLits (KnownNat, Nat, natVal)\n",
            "\n",
            "class (KnownNat (Size g), Typeable (g :: Type)) => Gen g where\n",
            "  type Size g :: Nat\n",
            "\n",
            "instance Gen Bool where\n",
            "  type Size Bool = 16\n",
            "\n",
            "instance Gen Char where\n",
            "  type Size Char = Size Bool\n",
            "\n",
            "newtype Seed g = Seed [Int]\n",
            "\n",
            "instance Gen g => Uniform (Seed g) where\n",
            "  uniformM _ = return (Seed (replicate (seedSize @g) 0))\n",
            "\n",
            "seedSize :: forall g. Gen g => Int\n",
            "seedSize = fromInteger (natVal (Proxy @(Size g)))\n",
            "\n",
            "genName :: forall g. Gen g => String\n",
            "genName = show (typeOf (Proxy @g))\n",
        ),
    )
    .expect("write Gen.hs");
    std::fs::write(
        root.join("Main.hs"),
        concat!(
            "{-# LANGUAGE DataKinds, TypeApplications #-}\n",
            "module Main where\n",
            "\n",
            "import Cls (Uniform (..))\n",
            "import Data.Proxy (Proxy (..))\n",
            "import Gen\n",
            "import GHC.TypeLits (natVal)\n",
            "\n",
            "main :: IO ()\n",
            "main = do\n",
            "  putStrLn (genName @Bool)\n",
            "  print (seedSize @Bool, seedSize @Char)\n",
            "  print (natVal (Proxy @(Size Char)))\n",
            "  Seed xs <- uniformM () :: IO (Seed Char)\n",
            "  print (length xs)\n",
        ),
    )
    .expect("write Main.hs");
    std::fs::create_dir(root.join("o")).expect("odir");
    let dirs = ["--odir", "o", "--hidir", "o", "--package-db", "o"];
    for module in ["Cls.hs", "Gen.hs", "Main.hs"] {
        bhc(root, &[&["-c", module], &dirs[..]].concat());
    }
    bhc(
        root,
        &[
            "o/Cls.o",
            "o/Gen.o",
            "o/Main.o",
            "-o",
            "prog",
            "--package-db",
            "o",
        ],
    );
    let run = Command::new(root.join("prog")).output().expect("prog runs");
    assert!(run.status.success(), "prog failed: {run:?}");
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "Proxy * Bool\n(16,16)\n16\n16\n"
    );
}
