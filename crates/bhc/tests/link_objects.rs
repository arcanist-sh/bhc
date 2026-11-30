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
