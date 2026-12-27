module Main where
import qualified GHC.Arr as Arr
import Data.Ix
import qualified GHC.Ix as Ix
main :: IO ()
main = do
  print (Ix.unsafeIndex (2 :: Int, 9) 5, Ix.unsafeIndex ('a', 'z') 'e')
  print (Ix.unsafeRangeSize (2 :: Int, 9), rangeSize ('a', 'c'))
  print (Ix.unsafeIndex ((0, 0), (2, 3)) (1 :: Int, 2 :: Int))
  print (Arr.unsafeIndex (1 :: Int, 4) 3)
