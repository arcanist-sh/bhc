module Helper (Semigroup(..), Monoid(..), Foo(..)) where

newtype Foo = Foo Int deriving Show

instance Semigroup Foo where
  Foo a <> Foo b = Foo (a + b)
