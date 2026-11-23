-- fail: Nothing in Maybe, [] in a list, an IOException in IO.
import Control.Exception

half :: Int -> Maybe Int
half n = if even n then Just (n `div` 2) else fail "odd"

evens :: Int -> [Int]
evens n = if even n then [n] else fail "odd"

main :: IO ()
main = do
  print (half 4, half 3)
  print (concatMap evens [1 .. 6])
  r <- try (fail "went wrong" :: IO ())
  putStrLn (either (\e -> "caught: " ++ show (e :: IOException)) (const "none") r)
