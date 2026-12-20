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
fn qualified_reexports_resolve_from_interface() {
    let _ = compile_in_order(&[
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
    ]);
}

/// A bare export never comes from a qualified import: pandoc-types exports the
/// Prelude's `(<>)` beside `import qualified Data.Text as T`, and recorded as
/// `Data.Text`'s it was `Text -> Text -> Text` for everyone importing it.
#[test]
fn bare_reexport_is_not_from_a_qualified_import() {
    let db = compile_in_order(&[(
        "Build",
        "module Build ((<>), size) where\n\
         import Data.Maybe\n\
         import qualified Data.Text as T\n\
         size :: T.Text -> Int\n\
         size = T.length\n",
    )]);
    let interface = bhc_interface::ModuleInterface::read_from_file(
        Utf8Path::from_path(db.path()).unwrap().join("Build.bhi"),
    )
    .unwrap();
    assert_eq!(
        interface.reexports.get("<>").map(String::as_str),
        Some("Data.Maybe")
    );
}

/// A name imported from a module of the program keeps the type its interface
/// gives it, also when a builtin has the same name: parsec's `optional`, which
/// returns `()`, was typed as `Control.Applicative`'s.
#[test]
fn imported_definition_wins_over_a_builtin_of_the_same_name() {
    let _ = compile_in_order(&[
        (
            "Comb",
            "module Comb (P (..), optional) where\n\
             newtype P a = P (String -> Maybe (a, String))\n\
             optional :: P a -> P ()\n\
             optional (P f) = P (\\s -> case f s of\n\
             \x20 Just (_, r) -> Just ((), r)\n\
             \x20 Nothing -> Just ((), s))\n",
        ),
        (
            "Through",
            "module Through (module Comb) where\nimport Comb\n",
        ),
        (
            "Reader",
            "module Reader (skip) where\n\
             import Through\n\
             skip :: P Char -> P ()\n\
             skip p = optional p\n",
        ),
    ]);
}

/// A module's own `Tree` does not get the instances of the bundled
/// `Data.Tree`, which it does not import: instances are looked up by the
/// type's name, and `length` called `Data.Tree`'s `foldr`.
#[test]
fn own_type_does_not_use_an_unimported_types_instance() {
    let db = compile_in_order(&[(
        "Own",
        "module Own (Tree (..), count) where\n\
         data Tree a = Leaf | Node (Tree a) a (Tree a)\n\
         instance Foldable Tree where\n\
         \x20 foldMap _ Leaf = mempty\n\
         \x20 foldMap f (Node l x r) = foldMap f l <> f x <> foldMap f r\n\
         count :: Tree Int -> Int\n\
         count t = sum t + length t\n",
    )]);
    let object = std::fs::read(db.path().join("Own.o")).unwrap();
    let foreign = b"Data.Tree.$instance";
    assert!(!object.windows(foreign.len()).any(|w| w == foreign));
}
