module Main where
import Data.Functor
import Control.Applicative
import Control.Monad
import qualified Data.Map as Map
import qualified Data.Set as Set
import qualified Data.IntMap as IM
import qualified Data.Sequence as Seq
import Data.Sequence (Seq, (><), (|>))
import Data.Foldable (toList)
pairUp :: (Functor f, Monad m) => f a -> m b -> m (f (a, b))
pairUp fa mb = mb <&> \b -> fa <&> \a -> (a, b)
main :: IO ()
main = do
  print (Just 3 <&> (+ 1) <&> (* (2 :: Int)))
  print (Just 1 $> 2 + (1 :: Int))
  print ((+ 1) <$!> [1, 2 :: Int])
  print (Just 1 <**> Just (+ (1 :: Int)))
  print (pairUp "ab" (Just True))
  getL <- pure 5 <&> (+ 1)
  print (getL :: Int)
  _ <- putStrLn "x" $> ()
  print (Map.toList (Map.fromList [(1 :: Int, 'a'), (2, 'b')] Map.\\ Map.fromList [(2 :: Int, 'z')]))
  print (Set.toList (Set.fromList "abc" Set.\\ Set.fromList "b" Set.\\ Set.fromList "c"))
  print (IM.toList (IM.fromList [(1, 'a'), (2, 'b')] IM.\\ IM.fromList [(2, ())]))
  print (toList (Seq.fromList [1 :: Int] >< Seq.fromList [2] >< Seq.fromList [3] >< (Seq.empty |> 4)))
  print (getConst (Const "x" :: Const String Int), getZipList (ZipList [1 :: Int]))
