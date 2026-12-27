{-# LANGUAGE RankNTypes #-}
module Main where
data Ops f = Ops { mapOp :: forall a b. (a -> b) -> f a -> f b, name :: String }
data Mon m = Mon { ret :: forall a. a -> m a, bnd :: forall a b. m a -> (a -> m b) -> m b }
listOps :: Ops []
listOps = Ops { mapOp = fmap, name = "list" }
maybeOps :: Ops Maybe
maybeOps = Ops fmap "maybe"
both :: Ops f -> f Int -> (f Int, f String)
both o x = (mapOp o (+ 1) x, mapOp o show x)
listM :: Mon []
listM = Mon { ret = \x -> [x], bnd = \m k -> concatMap k m }
seqM :: Mon m -> [m a] -> m [a]
seqM m [] = ret m []
seqM m (x : xs) = bnd m x (\v -> bnd m (seqM m xs) (\vs -> ret m (v : vs)))
main :: IO ()
main = do
  print (both listOps [1, 2])
  print (both maybeOps (Just 2))
  print (seqM listM [[1, 2], [3, 4 :: Int]])
  print (seqM listM ["ab", "c"])
  print (seqM (Mon pure (>>=)) [Just 1, Just (2 :: Int)])
