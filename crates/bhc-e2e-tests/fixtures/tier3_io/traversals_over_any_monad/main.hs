module Main where
import Control.Applicative
import Control.Monad
import Data.Foldable
import Data.Functor
import Data.Traversable

g0 :: Monad m => (Int -> m Int) -> [Int] -> m [Int]
g0 f xs = mapM f xs

g1 :: Monad m => (Int -> m Int) -> [Int] -> m [Int]
g1 f xs = forM xs f

g2 :: Monad m => (Int -> m Int) -> [Int] -> m [Int]
g2 f xs = traverse f xs

g3 :: Monad m => (Int -> m Int) -> [Int] -> m ()
g3 f xs = mapM_ f xs

g4 :: Monad m => (Int -> m Int) -> [Int] -> m ()
g4 f xs = forM_ xs f

g5 :: Monad m => (Int -> m Int) -> [Int] -> m ()
g5 f xs = traverse_ f xs

g6 :: Monad m => (Int -> m Int) -> [Int] -> m ()
g6 f xs = for_ xs f

g7 :: Monad m => (Int -> m Int) -> [Int] -> m [Int]
g7 f xs = sequence (map f xs)

g8 :: Monad m => (Int -> m Int) -> [Int] -> m ()
g8 f xs = sequence_ (map f xs)

g9 :: Monad m => (Int -> m Int) -> [Int] -> m ()
g9 f xs = sequenceA_ (map f xs)

g10 :: Monad m => (Int -> m Int) -> [Int] -> m [Int]
g10 f xs = replicateM 2 (f 1)

g11 :: Monad m => (Int -> m Int) -> [Int] -> m ()
g11 f xs = replicateM_ 2 (f 1)

g12 :: Monad m => (Int -> m Int) -> [Int] -> m [Int]
g12 f xs = zipWithM (\a b -> f (a + b)) xs xs

g13 :: Monad m => (Int -> m Int) -> [Int] -> m ()
g13 f xs = zipWithM_ (\a b -> f (a + b)) xs xs

g14 :: Monad m => (Int -> m Int) -> [Int] -> m Int
g14 f xs = foldM (\a b -> (a +) <$> f b) 0 xs

g15 :: Monad m => (Int -> m Int) -> [Int] -> m ()
g15 f xs = foldM_ (\a b -> (a +) <$> f b) 0 xs

g16 :: Monad m => (Int -> m Int) -> [Int] -> m Int
g16 f xs = foldrM (\a b -> (b +) <$> f a) 0 xs

g17 :: Monad m => (Int -> m Int) -> [Int] -> m Int
g17 f xs = foldlM (\b a -> (b +) <$> f a) 0 xs

g18 :: Monad m => (Int -> m Int) -> [Int] -> m [Int]
g18 f xs = filterM (\x -> (> 1) <$> f x) xs

g19 :: Monad m => (Int -> m Int) -> [Int] -> m ([Int], [Int])
g19 f xs = mapAndUnzipM (\x -> (,) x <$> f x) xs

g20 :: Monad m => (Int -> m Int) -> [Int] -> m ()
g20 f xs = when (length xs > 1) (void (f 1))

g21 :: Monad m => (Int -> m Int) -> [Int] -> m ()
g21 f xs = unless (length xs > 1) (void (f 1))

g22 :: Monad m => (Int -> m Int) -> [Int] -> m Int
g22 f xs = (f >=> f) 2

g23 :: Monad m => (Int -> m Int) -> [Int] -> m Int
g23 f xs = (f <=< f) 2

g24 :: Monad m => (Int -> m Int) -> [Int] -> m Int
g24 f xs = join (f <$> f 1)

g25 :: Monad m => (Int -> m Int) -> [Int] -> m Int
g25 f xs = liftM2 (+) (f 1) (f 2)

g26 :: Monad m => (Int -> m Int) -> [Int] -> m Int
g26 f xs = liftA2 (+) (f 1) (f 2)

g27 :: Monad m => (Int -> m Int) -> [Int] -> m Int
g27 f xs = ap ((+) <$> f 1) (f 2)

g28 :: Monad m => (Int -> m Int) -> [Int] -> m Int
g28 f xs = (f =<< f 1)

g29 :: Monad m => (Int -> m Int) -> [Int] -> m ()
g29 f xs = void (f 1)

g30 :: Monad m => (Int -> m Int) -> [Int] -> m Int
g30 f xs = (f 1 <&> (+ 1))

g31 :: Monad m => (Int -> m Int) -> [Int] -> m Char
g31 f xs = (f 1 $> 'a')

g32 :: Monad m => (Int -> m Int) -> [Int] -> m Int
g32 f xs = (f 1 <* f 2)

g33 :: Monad m => (Int -> m Int) -> [Int] -> m Int
g33 f xs = (f 1 *> f 2)

g34 :: Monad m => (Int -> m Int) -> [Int] -> m ()
g34 f xs = foldr (\x k -> f x >> k) (pure ()) xs

g35 :: Monad m => (Int -> m Int) -> [Int] -> m Int
g35 f xs = foldl (\k x -> k >>= \a -> (a +) <$> f x) (pure 0) xs

main :: IO ()
main = do
  print (0 :: Int, g0 Just [1, 2], g0 (\x -> [x, 10 * x]) [1, 2], g0 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g0 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (1 :: Int, g1 Just [1, 2], g1 (\x -> [x, 10 * x]) [1, 2], g1 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g1 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (2 :: Int, g2 Just [1, 2], g2 (\x -> [x, 10 * x]) [1, 2], g2 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g2 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (3 :: Int, g3 Just [1, 2], g3 (\x -> [x, 10 * x]) [1, 2], g3 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g3 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (4 :: Int, g4 Just [1, 2], g4 (\x -> [x, 10 * x]) [1, 2], g4 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g4 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (5 :: Int, g5 Just [1, 2], g5 (\x -> [x, 10 * x]) [1, 2], g5 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g5 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (6 :: Int, g6 Just [1, 2], g6 (\x -> [x, 10 * x]) [1, 2], g6 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g6 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (7 :: Int, g7 Just [1, 2], g7 (\x -> [x, 10 * x]) [1, 2], g7 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g7 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (8 :: Int, g8 Just [1, 2], g8 (\x -> [x, 10 * x]) [1, 2], g8 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g8 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (9 :: Int, g9 Just [1, 2], g9 (\x -> [x, 10 * x]) [1, 2], g9 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g9 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (10 :: Int, g10 Just [1, 2], g10 (\x -> [x, 10 * x]) [1, 2], g10 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g10 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (11 :: Int, g11 Just [1, 2], g11 (\x -> [x, 10 * x]) [1, 2], g11 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g11 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (12 :: Int, g12 Just [1, 2], g12 (\x -> [x, 10 * x]) [1, 2], g12 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g12 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (13 :: Int, g13 Just [1, 2], g13 (\x -> [x, 10 * x]) [1, 2], g13 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g13 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (14 :: Int, g14 Just [1, 2], g14 (\x -> [x, 10 * x]) [1, 2], g14 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g14 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (15 :: Int, g15 Just [1, 2], g15 (\x -> [x, 10 * x]) [1, 2], g15 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g15 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (16 :: Int, g16 Just [1, 2], g16 (\x -> [x, 10 * x]) [1, 2], g16 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g16 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (17 :: Int, g17 Just [1, 2], g17 (\x -> [x, 10 * x]) [1, 2], g17 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g17 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (18 :: Int, g18 Just [1, 2], g18 (\x -> [x, 10 * x]) [1, 2], g18 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g18 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (19 :: Int, g19 Just [1, 2], g19 (\x -> [x, 10 * x]) [1, 2], g19 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g19 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (20 :: Int, g20 Just [1, 2], g20 (\x -> [x, 10 * x]) [1, 2], g20 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g20 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (21 :: Int, g21 Just [1, 2], g21 (\x -> [x, 10 * x]) [1, 2], g21 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g21 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (22 :: Int, g22 Just [1, 2], g22 (\x -> [x, 10 * x]) [1, 2], g22 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g22 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (23 :: Int, g23 Just [1, 2], g23 (\x -> [x, 10 * x]) [1, 2], g23 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g23 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (24 :: Int, g24 Just [1, 2], g24 (\x -> [x, 10 * x]) [1, 2], g24 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g24 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (25 :: Int, g25 Just [1, 2], g25 (\x -> [x, 10 * x]) [1, 2], g25 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g25 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (26 :: Int, g26 Just [1, 2], g26 (\x -> [x, 10 * x]) [1, 2], g26 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g26 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (27 :: Int, g27 Just [1, 2], g27 (\x -> [x, 10 * x]) [1, 2], g27 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g27 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (28 :: Int, g28 Just [1, 2], g28 (\x -> [x, 10 * x]) [1, 2], g28 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g28 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (29 :: Int, g29 Just [1, 2], g29 (\x -> [x, 10 * x]) [1, 2], g29 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g29 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (30 :: Int, g30 Just [1, 2], g30 (\x -> [x, 10 * x]) [1, 2], g30 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g30 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (31 :: Int, g31 Just [1, 2], g31 (\x -> [x, 10 * x]) [1, 2], g31 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g31 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (32 :: Int, g32 Just [1, 2], g32 (\x -> [x, 10 * x]) [1, 2], g32 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g32 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (33 :: Int, g33 Just [1, 2], g33 (\x -> [x, 10 * x]) [1, 2], g33 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g33 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (34 :: Int, g34 Just [1, 2], g34 (\x -> [x, 10 * x]) [1, 2], g34 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g34 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
  print (35 :: Int, g35 Just [1, 2], g35 (\x -> [x, 10 * x]) [1, 2], g35 (\x -> if x > 1 then Left x else Right x) [1, 2, 3])
  g35 (\x -> print x >> pure (x + 1)) [1, 2] >>= print
