-- Word and Word64 are unsigned: bounds, ordering, division, show and
-- conversions, also in containers, sections, comprehensions and a
-- polymorphic Integral function.
import qualified Data.Map as M
import Data.List (sort, sortBy)
import Data.Ord (comparing)
import Data.Word

data R = R {name :: String, size :: Word64} deriving (Show, Eq, Ord)

big :: Word
big = maxBound - 3

half :: (Integral a) => a -> a
half x = x `div` 2

gt :: Word64 -> Bool
gt x = x > 10

main :: IO ()
main = do
  let top = maxBound :: Word64
  print top
  print (minBound :: Word64, maxBound :: Word)
  print (top > 1, top `div` 2, top `mod` 10)
  print (toInteger top, fromIntegral top :: Double)
  let w = 18446744073709551000 :: Word64
  print (w `quot` 3, w `rem` 7, compare w 5)
  print (fromIntegral (3 :: Int) - (5 :: Word64))
  let xs = [5, maxBound, 0, 7] :: [Word64]
  print xs
  print (sort xs, maximum xs, minimum xs)
  print (max 1 big, min 1 big, big)
  print (Just big, [Just (maxBound :: Word64)])
  print (R "a" maxBound)
  print (R "a" maxBound < R "a" 3)
  print (M.toList (M.fromList [(maxBound :: Word64, "hi"), (1, "lo")]))
  print (half big, half (maxBound :: Word64))
  print (sortBy (comparing negate) [1, 2, 3 :: Word64])
  print (fromIntegral (maxBound :: Word64) :: Int)
  print (fromIntegral (-1 :: Int) :: Word64, toInteger big + 1)
  print (big == maxBound - 3, show big, maxBound `quot` (2 :: Word))
  print (filter (> 10) xs, filter (\x -> x > 10) xs, filter gt xs)
  print [x | x <- xs, x > 10]
  print (map (`div` 2) xs)
