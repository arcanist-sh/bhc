-- Data.Ord's Down: the dual ordering, and getDown.
import Data.Ord (Down(..), comparing)
import Data.List (sortBy)
main :: IO ()
main = print (sortBy (comparing Down) [3,1,2 :: Int], getDown (Down (5 :: Int)))
