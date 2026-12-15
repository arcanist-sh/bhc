-- deepseq's NFData1/NFData2, Show2's liftShowList2, Data.Semigroup's
-- stimesIdempotent(Monoid), Data.Data's gcast1 and Data.Bifoldable
-- and Num on Sum/Product (unordered-containers).
module Main where

import Control.DeepSeq (NFData (..), NFData1 (..), NFData2 (..), rnf1, rnf2)
import Data.Bifoldable (Bifoldable (..), biList, bilength, bisum)
import Data.Data (gcast1)
import Data.Monoid (Product (..), Sum (..))
import Data.Semigroup (stimesIdempotent, stimesIdempotentMonoid)
import System.IO (fixIO)
import Data.Functor.Classes (Show2 (..), showsPrec2)

data Pair a b = Pair a b

instance NFData2 Pair where
  liftRnf2 l r (Pair x y) = l x `seq` r y

instance NFData a => NFData1 (Pair a) where
  liftRnf = liftRnf2 rnf

instance Show2 Pair where
  liftShowsPrec2 sa _ sb _ d (Pair x y) =
    showParen (d > 10) (showString "Pair " . sa 11 x . showString " " . sb 11 y)

instance Bifoldable Pair where
  bifoldMap f g (Pair a b) = f a `mappend` g b

main :: IO ()
main = do
  print (rnf2 (Pair (1 :: Int) "x"))
  print (rnf1 (Pair 'c' [True]))
  print (liftRnf (const ()) (Just 'q'))
  putStrLn (showsPrec2 0 (Pair (1 :: Int) 'z') "")
  let si d x = showsPrec d (x :: Int)
      sc d x = showsPrec d (x :: Char)
  putStrLn (liftShowList2 si (showList :: [Int] -> ShowS) sc (showList :: [Char] -> ShowS) [Pair 2 'a', Pair 3 'b'] "")
  print (stimesIdempotentMonoid (3 :: Int) "ab")
  print (stimesIdempotentMonoid (0 :: Int) "ab")
  print (stimesIdempotent (2 :: Int) [1, 2 :: Int])
  print (fmap (const ()) (gcast1 (Just [True]) :: Maybe (Maybe (Maybe Bool))))
  putStrLn (bifoldMap show (: []) (Pair (7 :: Int) 'x'))
  print (bifoldr (:) (\b acc -> b * 10 : acc) [] (Pair 1 (2 :: Int)))
  print (biList (Left 'q' :: Either Char Char), biList ('a', 'b'))
  print (bilength (Pair 'a' True), bisum (4 :: Int, 5))
  print (foldMap (\x -> if x == 'a' then Sum (1 :: Int) else Sum 0) "banana" == 3)
  print (getProduct (Product 4 * 5 :: Product Int))
  fixIO (\_ -> return (5 :: Int)) >>= print
