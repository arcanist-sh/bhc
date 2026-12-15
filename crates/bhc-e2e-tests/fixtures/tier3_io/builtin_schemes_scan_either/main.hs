-- Builtins whose types the checker did not know: their results printed
-- as numbers or addresses (`map isRight` gave 0/1, `scanl` over strings
-- gave pointers).
import Data.Char (isOctDigit)
import Data.Either (isLeft, isRight)
import Data.List (unfoldr)

main :: IO ()
main = do
  let es = [Left 'a', Right (1 :: Int)]
  print (map isRight es, filter isLeft es)
  print (scanl (+) 0 [1, 2, 3], scanr (+) 0 [1, 2, 3], scanl1 max [3, 1, 4], scanr1 (+) [1, 2, 3])
  print (scanl (flip (:)) [] "ab")
  print (scanr (\c acc -> c : acc) "" "xy")
  print (unfoldr (\n -> if n > 3 then Nothing else Just (show n, n + 1)) 1)
  print (map isOctDigit "078a")
  print (fmap isLeft (Just (Left 3 :: Either Int Int)))
