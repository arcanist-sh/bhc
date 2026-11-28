-- |
-- Module      : GHC.Show.Prec
-- Description : GHC.Show's helpers for writing Show instances
-- License     : BSD-3-Clause
--
-- What @GHC.Show@ exports beyond @showsPrec@ and friends. bhc builds
-- @GHC.Show@ into the compiler; an import of it also imports the names it
-- asks for from here (the companion imports of @bhc-lower@).
module GHC.Show.Prec
  ( appPrec
  , appPrec1
  , showSpace
  , showCommaSpace
  , showList__
  ) where

-- | The precedence of function application.
appPrec :: Int
appPrec = 10

-- | One more than 'appPrec': the precedence of an argument.
appPrec1 :: Int
appPrec1 = 11

-- | A space.
showSpace :: ShowS
showSpace = showChar ' '

-- | A comma and a space.
showCommaSpace :: ShowS
showCommaSpace = showString ", "

-- | A bracketed, comma-separated list shown with the element shower.
showList__ :: (a -> ShowS) -> [a] -> ShowS
showList__ _ [] s = "[]" ++ s
showList__ showx (x : xs) s = '[' : showx x (go xs)
  where
    go [] = ']' : s
    go (y : ys) = ',' : showx y (go ys)
