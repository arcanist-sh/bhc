-- `>>` (a `do` statement without a binding, `*>`) at the list monad: a
-- `guard` statement crashed under the closure IO model and was ignored under
-- the eager one.
import Control.Monad (guard, when)

pyth :: Int -> [(Int, Int, Int)]
pyth n = do
  a <- [1 .. n]
  b <- [a .. n]
  c <- [b .. n]
  guard (a * a + b * b == c * c)
  return (a, b, c)

main :: IO ()
main = do
  print (pyth 15)
  print ([1, 2, 3 :: Int] >>= \a -> guard (a > 1) >> return (a, a))
  print ([1, 2 :: Int] >> "ab", [(), ()] *> [True])
  print (do { x <- "ab"; [(), ()]; return x })
  when True (putStrLn "io") >> putStrLn "still io"
