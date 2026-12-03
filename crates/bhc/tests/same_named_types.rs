//! Types of one name from two modules are two types (BHC-BRIEF-0012): the
//! checker unified them by name.

use std::process::Command;

#[test]
fn a_type_is_not_another_modules_type_of_its_name() {
    let dir = tempfile::tempdir().expect("temp dir");
    let write = |name: &str, text: &str| {
        std::fs::write(dir.path().join(name), text).expect("write module");
    };
    write(
        "X1.hs",
        "module X1 where\ndata Tok = TA Int | TB\n\ntokSize :: Tok -> Int\ntokSize (TA n) = n\ntokSize TB = 0\n",
    );
    write("X2.hs", "module X2 where\ndata Tok = Sym Char\n");
    write(
        "Main.hs",
        "module Main where\nimport X1 (tokSize)\nimport X2 (Tok (..))\n\nmain :: IO ()\nmain = print (tokSize (Sym 'x'))\n",
    );
    for command in [&["check"][..], &["-o", "prog"][..]] {
        let out = Command::new(env!("CARGO_BIN_EXE_bhc"))
            .current_dir(dir.path())
            .env_remove("BHC_IO_MODEL")
            .args(command)
            .args(["Main.hs", "X1.hs", "X2.hs"])
            .output()
            .expect("bhc runs");
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(!out.status.success(), "{command:?} accepted it:\n{text}");
    }
}
