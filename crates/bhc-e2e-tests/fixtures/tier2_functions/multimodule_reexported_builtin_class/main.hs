-- A source module re-exporting a builtin class with its methods, imported
-- qualified with an explicit method list (pretty imports Data.Semigroup this
-- way). The method keeps its type: the result shows as `Foo 3`.
module Main where

import qualified Helper as S ( Semigroup((<>)), Foo(..) )
import qualified Data.Semigroup as Semi ( Semigroup((<>)) )

main :: IO ()
main = do
  print ((S.<>) (S.Foo 1) (S.Foo 2))
  print ((Semi.<>) (S.Foo 3) (S.Foo 4))
  print ((Semi.<>) [1 :: Int] [2])
