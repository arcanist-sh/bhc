{-# LANGUAGE DeriveTraversable, StandaloneDeriving, UndecidableInstances #-}
module Main where
import Data.Foldable (toList)
import qualified Data.Map as M
data Rose t a = Rose a (t (Rose t a)) deriving (Functor, Foldable, Traversable)
deriving instance (Show a, Show (t (Rose t a))) => Show (Rose t a)
newtype Wrap f a = Wrap { unwrap :: f [a] } deriving (Functor, Foldable, Traversable)
data Free f a = Pure a | Free (f (Free f a)) deriving (Functor, Foldable, Traversable)
data Two f g a = Two (f a) Int (g a) | None deriving (Functor, Foldable, Traversable)
bump :: (Functor f, Foldable f) => f Int -> Int
bump x = sum (fmap (+ 1) x)
main :: IO ()
main = do
  let r = Rose 1 [Rose 2 [], Rose 3 [Rose 4 []]] :: Rose [] Int
      m = Rose 1 (Just (Rose 2 Nothing)) :: Rose Maybe Int
      w = Wrap (Just [1, 2, 3 :: Int])
      fr = Free [Pure 1, Free [Pure 2, Pure (3 :: Int)]]
      t = Two (Just 5) 100 (M.fromList [('a', 6), ('b', 7 :: Int)])
  print (fmap (* 2) r, sum r, toList r, maximum r, length r)
  print (fmap show m, sum m, elem 2 m)
  print (toList (fmap (+ 1) w), sum w, unwrap (fmap negate w))
  print (sum fr, toList (fmap show fr))
  print (sum t, toList (fmap (* 2) t), foldr (:) [] (None :: Two Maybe [] Int))
  print (bump r, bump m, bump w, bump fr, bump t)
  print (traverse (\x -> if x > 0 then Just (x + 1) else Nothing) r)
  print (fmap toList (traverse (\x -> [x, x * 10]) m))
  mapM_ print =<< traverse (\x -> print x >> return (x * x)) t
