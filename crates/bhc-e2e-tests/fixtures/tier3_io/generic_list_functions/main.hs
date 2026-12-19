module Main where
import Data.List
import Data.Int

tk :: Integral n => n -> [a] -> ([a], [a])
tk n xs = (genericTake n xs, genericDrop n xs)
ix :: Integral n => [a] -> n -> a
ix = genericIndex
avg :: Fractional f => [f] -> f
avg xs = sum xs / genericLength xs

main :: IO ()
main = do
  print (genericTake (2 ^ (64 :: Int) :: Integer) "abc")
  print (genericTake (negate (2 ^ (64 :: Int)) + 2 :: Integer) "abc")
  print (tk (2 ^ (65 :: Int) + 1 :: Integer) "abc", tk (1 :: Int8) "abc")
  print (ix "abc" (2 :: Integer), ix [1.5, 2.5 :: Double] (1 :: Int))
  print (avg [1, 2, 4.5 :: Double])
