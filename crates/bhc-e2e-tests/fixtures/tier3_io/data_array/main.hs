-- Data.Array, Data.Array.IArray/Unboxed and Data.Ix as bundled Haskell:
-- construction, indexing (Int, Char, pairs), updates, accumArray, ixmap,
-- the Functor/Foldable instances and Show at Int; a function with two Ix
-- dictionaries selects each from its own (the ixmap segfault).
import Data.Array
import qualified Data.Array.Unboxed as U
import Data.Ix (inRange, index, range, rangeSize)

grid :: Array (Int, Int) Int
grid = listArray ((0, 0), (1, 2)) [1 ..]

letters :: Array Char Int
letters = accumArray (+) 0 ('a', 'e') [(c, 1) | c <- "abracadabra", inRange ('a', 'e') c]

squares :: U.UArray Int Int
squares = U.listArray (1, 5) [i * i | i <- [1 .. 5]]

sizes :: (Ix i, Ix j) => (i, i) -> (j, j) -> (Int, Int)
sizes a b = (rangeSize a, rangeSize b)

main :: IO ()
main = do
  print (listArray (0, 2) [4, 0, 5] :: Array Int Int)
  print (grid ! (1, 0), elems grid, rangeSize (bounds grid))
  print (elems letters, letters ! 'b', bounds letters)
  print (elems (grid // [((0, 1), 99)]), elems (accum (*) grid [((1, 2), 10)]))
  print (elems (ixmap (0, 2) (\i -> (1, i)) grid))
  print (fmap negate grid ! (0, 2), sum grid, length grid, maximum letters)
  print (grid == grid, grid == fmap id (grid // [((0, 0), 5)]))
  print (squares U.! 3, U.bounds squares, U.elems squares, U.amap (+ 1) squares U.! 5 :: Int)
  print (sizes (0 :: Int, 2) ((0, 0) :: (Int, Int), (1, 1)))
  print (range ((0, 0), (1, 1) :: (Int, Int)), index ((0, 0), (2, 3) :: (Int, Int)) (1, 2))
  print (elems (array (1, 3) [(3, 30), (1, 10), (2, 20)] :: Array Int Int))
  print (accumArray (+) 0 (0, 2) [(0, 1), (2, 5), (0, 3)] :: Array Int Int)
  print grid
  print letters
  print (listArray (1, 2) ["one", "two"] :: Array Int String)
