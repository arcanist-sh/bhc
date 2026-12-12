-- `(==)`, `(/=)`, `(<)`, … passed as functions at strings, lists, `Maybe`,
-- tuples and `Integer` (the wrapper closure compared addresses).
import Data.List (groupBy, nubBy)

eqBy :: (a -> a -> Bool) -> a -> a -> Bool
eqBy f x y = f x y

main :: IO ()
main = do
  print (groupBy (==) (words "the the a b b"))
  print (nubBy (==) [[1], [1], [2 :: Int]], eqBy (==) "ab" "ab")
  print (zipWith (==) ["a", "b"] ["a", "c"], zipWith (/=) [Just 'x'] [Just 'x'])
  print (zipWith (<) ["a", "b"] ["b", "a"], zipWith (>=) [(1 :: Int, 'b')] [(1, 'a')])
  print (zipWith (==) [2 ^ 70, 1] [2 ^ 70, 2 :: Integer], map (uncurry (==)) [("q", "q")])
  print (groupBy (==) [1, 1, 2 :: Int])
