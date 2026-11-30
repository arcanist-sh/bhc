-- Data.Bifunctor's class: the Either, pair and triple instances, and a user
-- instance written with Either's bimap (async's ConcurrentlyE).
module Main where

import Data.Bifunctor

newtype Wrap e a = Wrap (Either e a)

instance Bifunctor Wrap where
  bimap f g (Wrap x) = Wrap (bimap f g x)

unwrap :: Wrap e a -> Either e a
unwrap (Wrap x) = x

main :: IO ()
main = do
  print (bimap (+ 1) show (Left 3 :: Either Int Bool))
  print (first length ("abc", True))
  print (second not ("abc", True))
  print (first show (Left 5 :: Either Int Char))
  print (second (* 2) (Right 21 :: Either String Int))
  print (unwrap (bimap length (* 10) (Wrap (Right 4) :: Wrap String Int)))
  print (bimap negate reverse ('x', 1 :: Int, "ab"))
