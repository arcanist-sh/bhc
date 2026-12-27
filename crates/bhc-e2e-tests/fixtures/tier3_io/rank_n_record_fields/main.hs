{-# LANGUAGE RankNTypes #-}
module Main where
data Sh = Sh { runSh :: forall a. Show a => a -> String, tag :: Int }
data Ops f = Ops { mapOp :: forall a b. (a -> b) -> f a -> f b, name :: String }
newtype NT f g = NT { runNT :: forall a. f a -> g a }
newtype AddN = AddN { addN :: forall a. (Num a, Show a) => a -> a -> (a, String) }
number :: Sh -> Sh
number s = s { tag = tag s + 1 }
sq :: (forall a. Num a => a -> a) -> (Int, Integer, Double) -> (Int, Integer, Double)
sq f (a, b, c) = (f a, f b, f c)
cmp :: (forall a. Ord a => a -> a -> Bool) -> Int -> Bool
cmp f n = f n 3 && f 'a' 'b' && f [1.5 :: Double] [2]
twiceN :: (forall a. Num a => a -> a) -> (forall a. Num a => a -> a)
twiceN f = \x -> f (f x)
main :: IO ()
main = do
  let sh = Sh { runSh = \x -> "<" ++ show x ++ ">", tag = 1 }
  putStrLn (runSh sh (Just 'x') ++ runSh sh [1.5 :: Double] ++ show (tag (number sh)))
  putStrLn (runSh sh $ "q")
  print (map (runSh (number sh)) [True, False])
  let o :: Ops []
      o = Ops { mapOp = fmap, name = "list" }
  print (mapOp o (+ 1) [1, 2 :: Int], mapOp o show [True], name o)
  print (runNT (NT (\m -> case m of { Just x -> [x]; Nothing -> [] })) (Just 'c'))
  print (addN (AddN (\x y -> (x + y * 2, show x))) 2.5 (1 :: Double))
  print (addN (AddN (\x y -> (x + y * 2, show x))) 2 (1 :: Int))
  print (sq (\x -> x * x - 1) (3, 2 ^ 70, 0.5))
  print (sq negate (3, 4, 0.5))
  print (sq (twiceN (\x -> x * 3)) (1, 2, 0.5))
  print (cmp (\x y -> x < y) 2, cmp (<=) 4)
