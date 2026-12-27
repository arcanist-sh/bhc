//! Standalone type families reduce in the modules that import them.
//!
//! Only associated types crossed an interface file, so a closed family's
//! equations and `type instance` declarations were unknown to importers:
//! uuid-types failed with "expected `ByteSink`, found `->`".

use bhc_driver::CompilerBuilder;
use camino::{Utf8Path, Utf8PathBuf};

/// Compiles each module to an object and an interface, in order, the later
/// ones against the earlier ones' interfaces.
fn compile_in_order(modules: &[(&str, &str)]) -> tempfile::TempDir {
    let src = tempfile::tempdir().unwrap();
    let db = tempfile::tempdir().unwrap();
    let src_path = Utf8Path::from_path(src.path()).unwrap();
    let db_path = Utf8PathBuf::from(db.path().to_str().unwrap());

    for &(name, text) in modules {
        let file = src_path.join(format!("{name}.hs"));
        std::fs::write(&file, text).unwrap();
        CompilerBuilder::new()
            .compile_only(true)
            .odir(db_path.clone())
            .hidir(db_path.clone())
            .package_db(db_path.clone())
            .build()
            .unwrap()
            .compile_module_only(file)
            .unwrap_or_else(|e| panic!("{name} should compile: {e:?}"));
        assert!(db_path.join(format!("{name}.o")).exists());
    }
    db
}

#[test]
fn family_equations_reach_importers() {
    let _ = compile_in_order(&[
        (
            "Families",
            "{-# LANGUAGE TypeFamilies #-}\n\
             module Families (Elem', Sink, Pick, Open) where\n\
             import Data.Word\n\
             type family Elem' c where\n\
             \x20 Elem' [a] = a\n\
             \x20 Elem' (Maybe a) = a\n\
             type Sink b g = Takes g b\n\
             type family Takes g b where\n\
             \x20 Takes Word8 b = Word8 -> b\n\
             \x20 Takes Word16 b = Word8 -> Word8 -> b\n\
             type family Pick a b where\n\
             \x20 Pick Int b = b\n\
             \x20 Pick a b = a\n\
             type family Open a\n\
             type instance Open Int = Bool\n",
        ),
        (
            "User",
            "{-# LANGUAGE TypeFamilies #-}\n\
             module User (e, w, p, o) where\n\
             import Data.Word\n\
             import Families\n\
             type instance Open Char = Int\n\
             e :: Elem' (Maybe Int) -> Int\n\
             e x = x + 1\n\
             w :: Sink Int Word16\n\
             w a b = fromIntegral a * 256 + fromIntegral b\n\
             p :: Pick Int Char -> Pick Bool Char -> String\n\
             p c b = c : show b\n\
             o :: Open Int -> Open Char -> Int\n\
             o True n = n + 1\n\
             o False _ = 0\n",
        ),
    ]);
}
