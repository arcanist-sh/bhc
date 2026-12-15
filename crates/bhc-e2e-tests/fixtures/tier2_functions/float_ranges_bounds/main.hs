import Data.List (maximumBy, minimumBy)
import Data.Ord (comparing)

-- Floating-point ranges, subtract at any Num, tuple bounds, and which of
-- several equal extrema maximumBy/minimumBy return.
main :: IO ()
main = do
  print [1.0, 1.5 .. 3.0 :: Double]
  print [1.0 .. 3.0 :: Double]
  print [1.5 .. 3.0 :: Double]
  print [3.0, 2.5 .. 1.0 :: Double]
  print (take 3 [0.5 ..] :: [Double])
  print (take 3 [0.1, 0.2 ..] :: [Double])
  print [1, 1.25 .. 2 :: Float]
  print (subtract 1.5 (4 :: Double), subtract 3 (10 :: Integer), map (subtract 1) [5, 6 :: Int])
  print (minBound :: (Bool, Char), maxBound :: (Bool, Ordering))
  print (minBound :: (Int, Bool, ()))
  let ws = words "the quick brown fox jumps over"
  print (maximumBy (comparing length) ws, minimumBy (comparing length) ws)
