module Main where

-- Functions over any functor or monad, at `Either`, functions and pairs.
mapF :: Functor f => (a -> b) -> f a -> f b
mapF = fmap

both :: Applicative f => f a -> f b -> f (a, b)
both a b = (,) <$> a <*> b

keep :: Applicative f => f a -> f b -> f (a, b)
keep a b = both (a <* b) (a *> b)

andThen :: Monad m => m a -> (a -> m b) -> m b
andThen m f = m >>= \x -> f x

total :: Monad m => (Int -> m Int) -> [Int] -> m Int
total f = go 0
  where
    go acc [] = return acc
    go acc (x : xs) = do
      y <- f x
      go (acc + y) xs

small :: Int -> Either String Int
small x = if x > 2 then Left ("big " ++ show x) else Right x

main :: IO ()
main = do
  print (mapF (+ 1) (Right 2 :: Either String Int), mapF (+ 1) (Left "e" :: Either String Int))
  print (mapF (+ 1) ('a', 2 :: Int), mapF (+ 1) (* 2) (5 :: Int))
  print (both (small 1) (small 2), both (small 1) (small 3), both (small 4) (small 3))
  print (keep (small 1) (small 2), keep (+ 1) (* 2) (5 :: Int))
  print (small 2 `andThen` small, small 2 `andThen` (small . (+ 1)))
  print (total small [1, 2, 1], total small [1, 5, 1])
  print (total (\x r -> x * r) [1, 2, 3] 10)
  print (((+ 1) `andThen` \a r -> (a, r)) (5 :: Int))
