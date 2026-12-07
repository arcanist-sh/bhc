-- `comparing` with a key that is not a bare constructor: the keys'
-- `Ord` is the key type's (`Down`'s), not a machine-integer compare.
import Data.List (sortBy, sortOn)
import Data.Ord (Down (..), comparing)

data Box = Box Int deriving (Eq, Ord, Show)

main :: IO ()
main = do
  let xs = [("a", 1 :: Int), ("b", 3), ("c", 2)]
  print (sortBy (comparing (Down . snd)) xs)
  print (sortBy (comparing (\p -> Down (snd p))) xs)
  print (sortOn (Down . snd) xs)
  print (comparing (Down . fst) (1 :: Int, 'a') (2, 'b'))
  print (comparing Down (1 :: Int) 2)
  print (sortBy (comparing (Box . negate . snd)) xs)
  print (sortBy (comparing snd) xs)
