module Main where
import Data.Bits
import Data.Ratio
import Data.Function
import Data.Functor
import Data.List
import Control.Applicative
import Control.Monad
import Data.Complex
import qualified Data.Map as Map
import qualified Data.Sequence as Seq
import Data.Sequence ((<|), (|>), (><))
import Data.Foldable (toList)
main :: IO ()
main = do
  print (1 + 2 % 3 :: Rational)
  print (1 .|. 2 .&. 6 `xor` (3 :: Int))
  print (6 .&. 3 + 1 :: Int)
  print (([1, 2, 3] \\ [1]) ++ [9 :: Int])
  print (1 + 2 & (* 3) & subtract (1 :: Int))
  print (Just 3 <&> (+ 1) <&> (* (2 :: Int)))
  print (Just 1 $> 2 + (1 :: Int))
  print (length [1, 2] + [5, 6, 7] !! 1 * (2 :: Int))
  print (2 ^ 3 ^ 2 + 1 :: Int, 2 ** 3 ** (2 :: Double), 2 ^^ (2 :: Int) * (3 :: Double))
  print (1 :+ (2 * 3) :: Complex Double)
  print (Map.fromList [(1, 'a')] Map.! 1 == 'a')
  print (2 * Map.fromList [(1, 5)] Map.! (1 :: Int) + (1 :: Int))
  print (toList (1 <| 2 <| (Seq.empty |> 3 |> (4 :: Int))) `seq` ())
  print (toList (Seq.fromList [1] >< Seq.fromList [2] >< Seq.fromList [3 :: Int]))
  print (Just [1] <> Just [2] <|> Nothing <|> Just [3 :: Int])
  print (10 `div` 3 * 2 `mod` 4 + (1 :: Int), 7 `divMod` 2 == (3, 1 :: Int))
  print (shiftL 1 3 + 1 `shiftL` 2 .|. (1 :: Int))
  print (5 `elem` [1, 2] ++ [5 :: Int] && not False)
  print ("ab" `isPrefixOf` "abc" && 'a' `elem` "a" || False)
  print (Just (* 2) <*> Just 3 <* Just 'x' <|> (Nothing :: Maybe Int))
  print (((+) `on` length) [1 :: Int] [2, 3])
  print (void $ Just 1 >>= \x -> guard (x > (0 :: Int)) >> Just x)
