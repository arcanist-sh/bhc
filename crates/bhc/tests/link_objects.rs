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
