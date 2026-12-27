module Main where

import Control.Applicative
import Control.Monad
import Data.Functor

-- Functor, Applicative and Monad operations as values at `Maybe`, lists,
-- `Either` and pairs.
main :: IO ()
main = do
  print (zipWith (<*>) [Just (+1), Nothing] [Just 2, Just (3::Int)])
  print (map (fmap (+1)) [Just 2, Nothing :: Maybe Int])
  print (zipWith fmap [(+1), (*2)] [Just 2, Just (3::Int)])
  print (zipWith (<$>) [(+1), (*2)] [[1,2],[3::Int]])
  print (zipWith (*>) [Just 1, Nothing] [Just 'a', Just 'b'])
  print (zipWith (<*) [Just 'x', Just 'y'] [Just 1, Nothing])
  print (zipWith (>>=) [Just 1, Just 2] [\x -> Just (x + 1), const (Nothing :: Maybe Int)])
  print (zipWith (>>) [[1,2],[3]] ["ab","c"])
  print (zipWith (<*>) [[(+1),(*2)]] [[10,20::Int]])
  print (zipWith (<$) "ab" [Just 1, Nothing])
  print (zipWith (<|>) [Nothing, Just 1] [Just 2, Just (3::Int)])
  print ((<*>) <$> [Just (+1)] <*> [Just 2, Nothing :: Maybe Int])
  print (map (pure :: a -> Maybe a) "ab")
  print ((map return "ab" :: [Maybe Char]))
  print (map join [Just (Just 'a'), Nothing])
  print (zipWith (liftA2 (,)) [Just 1, Nothing] [Just 'a', Just 'b'])
  print (zipWith (=<<) [\x -> [x, x + 1 :: Int]] [[1, 5]])
  print (map void [Just 'a', Nothing])
  print (map (<&> succ) [Just 'a', Nothing])
  print (map (Just 'q' <*) [Just 1, Nothing])
  print (zipWith (<*>) [Right (+1), Left "e"] [Right 1, Right (2 :: Int)])
  print (map (fmap (+1)) [(True, 1 :: Int)])
  print (map (>>= Just . succ) [Just 'a'])
  print (foldr (\a b -> (:) <$> a <*> b) (Just []) [Just 1, Just (2::Int)])
  print ((foldr . liftA2) (:) (pure []) [Just 1, Just (2::Int)])
  print (map (traverse (\x -> if x > 0 then Just x else Nothing)) [[1,2],[0::Int]])
  print (fmap length ('a', "xyz"), succ <$> (1 :: Int, 'a'))
  print (map (<&> not) [(1 :: Int, True)], void ('a', 'b'))
