module Lib (MyAlt (..)) where

import Control.Applicative

newtype MyAlt f a = MyAlt { getMyAlt :: f a }

instance Alternative f => Semigroup (MyAlt f a) where
  MyAlt a <> MyAlt b = MyAlt (a <|> b)

instance Alternative f => Monoid (MyAlt f a) where
  mempty = MyAlt empty
