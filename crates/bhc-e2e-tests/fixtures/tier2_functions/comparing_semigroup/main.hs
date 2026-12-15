import Data.List (sortBy, sortOn, maximumBy, minimumBy)
import Data.Ord (comparing)

data P = P { name :: String, age :: Int, score :: Double } deriving Show

byAgeThenName :: P -> P -> Ordering
byAgeThenName = comparing age <> comparing name

main :: IO ()
main = do
  let ps = [P "bo" 30 1.5, P "al" 30 2.0, P "cy" 25 0.5]
  mapM_ print (sortBy byAgeThenName ps)
  mapM_ print (sortBy (comparing score <> comparing age <> comparing name) ps)
  print (map name (sortBy (flip (comparing age) <> comparing name) ps))
  print (name (maximumBy (comparing age <> comparing name) ps))
  print (name (minimumBy (comparing age) ps))
  print (map name (sortOn negate' ps))
  print (compare 1 2 <> compare 3 3, EQ <> GT, mconcat [EQ, LT, GT])
  where negate' p = negate (age p)
