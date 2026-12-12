-- A function that throws, its result read by a builtin (`fst`, `maybe`,
-- `length`, `show`) inside `try (evaluate ..)`: the exception is caught, and
-- the builtin never reads the thrown sentinel as a value.
import Control.Exception

pair :: Int -> (Int, Int)
pair n = if n > 0 then error "pair" else (n, n)

opt :: Int -> Maybe Int
opt n = if n > 0 then error "opt" else Just n

items :: Int -> [Int]
items n = if n > 0 then error "items" else [n]

outcome :: Either ErrorCall String -> String
outcome = either (\e -> "caught " ++ takeWhile (/= '\n') (show e)) id

main :: IO ()
main = do
  r1 <- try (evaluate (fst (pair 1)))
  putStrLn (outcome (fmap show (r1 :: Either ErrorCall Int)))
  r2 <- try (evaluate (snd (pair 0)))
  putStrLn (outcome (fmap show (r2 :: Either ErrorCall Int)))
  r3 <- try (evaluate (maybe 0 (+ 1) (opt 2)))
  putStrLn (outcome (fmap show (r3 :: Either ErrorCall Int)))
  r4 <- try (evaluate (length (items 3)))
  putStrLn (outcome (fmap show (r4 :: Either ErrorCall Int)))
  r5 <- try (evaluate (length (show (pair 4))))
  putStrLn (outcome (fmap show (r5 :: Either ErrorCall Int)))
  r6 <- try (evaluate (sum (reverse (items 0))))
  putStrLn (outcome (fmap show (r6 :: Either ErrorCall Int)))
  putStrLn "done"
