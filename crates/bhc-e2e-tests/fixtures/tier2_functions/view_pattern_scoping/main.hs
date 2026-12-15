{-# LANGUAGE ViewPatterns, MultiWayIf #-}
-- A view pattern under an as-pattern binds its variable for the body and
-- the where clause (it was dropped when the other arguments were plain
-- variables); a multi-way if inside a guard ends where the enclosing
-- guard's next alternative starts; `import Prelude hiding (length)` after
-- a module's `length` leaves that module's.
module Main where

import qualified Data.Text as T
import Data.Text (length)
import Prelude hiding (length)

f :: Int -> Int -> Int
f a@(negate -> n) b = go 0
  where
    go k = k + n + a + b

search :: Int -> Int -> (Int, Int)
search a@(negate -> n) b@(succ -> m) = go 0
  where
    lim = a + 5
    go ix
      | let ix2 = ix * 2
      , lim >= ix2 + 1 =
          if | n + ix2 == m -> (ix, b)
             | otherwise -> go (ix + 1)
      | otherwise
      = (a, -1)

main :: IO ()
main = do
  print (f 10 20)
  print (search 10 20, search 3 (-6))
  print (length (T.pack "four"))
