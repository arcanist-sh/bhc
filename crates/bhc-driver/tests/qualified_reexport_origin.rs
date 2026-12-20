//! Regression: a name exported under its qualifier (`module Facade
//! (C.pick) where import qualified Origin as C`) must be found through the
//! facade's interface.
//!
//! The interface recorded an empty origin for it, because only unqualified
//! imports were candidates, so a module using the facade's `pick` failed with
//! "`pick` is not implemented by bhc". parser-combinators re-exports `choice`
//! from `Control.Monad.Combinators` this way.

use bhc_driver::CompilerBuilder;
use camino::{Utf8Path, Utf8PathBuf};

#[test]
fn qualified_reexports_resolve_from_interface() {
    let src = tempfile::tempdir().unwrap();
    let db = tempfile::tempdir().unwrap();
    let src_path = Utf8Path::from_path(src.path()).unwrap();
    let db_path = Utf8PathBuf::from(db.path().to_str().unwrap());

    let modules = [
        (
            "Origin",
            "module Origin (pick, same, Shape (..)) where\n\
             pick :: Int -> Int\n\
             pick = (+ 1)\n\
             same :: Eq a => a -> a -> Bool\n\
             same a b = a == b\n\
             data Shape = Dot | Line Int\n",
        ),
        (
            "Facade",
            "module Facade (C.pick, C.same, C.Shape (..)) where\n\
             import Data.Maybe\n\
             import qualified Origin as C\n",
        ),
        (
            "User",
            "module User (go, eq, len) where\n\
             import Facade\n\
             go :: Int\n\
             go = pick 3\n\
             eq :: Bool\n\
             eq = same 'a' 'b'\n\
             len :: Shape -> Int\n\
             len Dot = 0\n\
             len (Line n) = n\n",
        ),
    ];
    for (name, text) in modules {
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
}
