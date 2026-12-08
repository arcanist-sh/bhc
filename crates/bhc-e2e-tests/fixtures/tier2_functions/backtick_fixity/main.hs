-- Backtick operators take base's fixities (`div`/`mod` infixl 7, `on` infixl 0,
-- the shifts infixl 8) and a module's own declarations, not always infixl 9.
import Data.Bits (shiftL, xor, (.&.))
import Data.Function (on)
import Data.Char (toLower)
import Data.List (groupBy)

infixl 6 `plus`
plus :: Int -> Int -> Int
plus = (+)

main :: IO ()
main = do
  print (10 ^ 20 `mod` (7 :: Integer), 2 ^ 70 `div` (2 :: Integer), 3 * 10 ^ 2 `mod` (7 :: Int))
  print (2 * 7 `div` 2 :: Int, 17 `mod` 5 * 2 :: Int, 7 `quot` 2 + 1 :: Int, 1 + 9 `rem` 4 :: Int)
  print (1 `shiftL` 2 + 1 :: Int, 5 `xor` 3 .&. 1 :: Int, 1 `shiftL` 3 `shiftL` 1 :: Int)
  print (((==) `on` map toLower) "AbC" "abc", groupBy ((==) `on` (`div` 10)) [1, 5, 12, 15, 23 :: Int])
  print (3 `elem` [1, 2, 3 :: Int] && True, 2 `plus` 3 * 4, length [] `seq` 1 + 1 :: Int)
  print (sum [1 .. 10 :: Int] `div` 2 - 1, negate 7 `mod` 3 :: Int)
