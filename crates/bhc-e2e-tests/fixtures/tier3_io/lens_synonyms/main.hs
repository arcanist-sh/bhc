{-# LANGUAGE RankNTypes #-}
module Main where
import Data.Functor.Identity
import Data.Functor.Const
type Lens s a = forall f. Functor f => (a -> f a) -> s -> f s
ix' :: Int -> Lens [a] a
ix' 0 f (x:xs) = fmap (: xs) (f x)
ix' n f (x:xs) = fmap (x :) (ix' (n - 1) f xs)
ix' _ _ [] = error "ix"
fstL :: Lens (a, b) a
fstL f (a, b) = fmap (\a' -> (a', b)) (f a)
over' :: Lens s a -> (a -> a) -> s -> s
over' l g = runIdentity . l (Identity . g)
view' :: Lens s a -> s -> a
view' l = getConst . l Const
showIt :: Int -> (forall a. Show a => a -> String)
showIt n x = replicate n '*' ++ show x
pick :: Bool -> forall a. Num a => a -> a
pick b = if b then (+ 1) else (* 2)
main :: IO ()
main = do
  print (over' (ix' 1) (* 10) [1, 2, 3 :: Int])
  print (view' (ix' 2) "abc")
  print (over' fstL not (True, 'x'), view' fstL ('q', ()))
  putStrLn (showIt 2 (Just 'c') ++ showIt 1 [1.5 :: Double])
  print (pick True (3 :: Int), pick False (2.5 :: Double))
