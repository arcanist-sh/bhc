{-# LANGUAGE Arrows #-}
module Main where
import Control.Arrow (Kleisli (..), returnA)
import qualified Control.Arrow as A
import qualified Control.Category as Cat

-- A stream function, to see that the arrow itself is threaded.
newtype SF a b = SF { runSF :: [a] -> [b] }
instance Cat.Category SF where
  id = SF id
  SF g . SF f = SF (g . f)
instance A.Arrow SF where
  arr f = SF (map f)
  first (SF f) = SF (\xs -> let (as, cs) = unzip xs in zip (f as) cs)

delay :: a -> SF a a
delay x = SF (x :)

data P = P { px :: Int, py :: Int }

sums :: SF Int (Int, Int)
sums = proc x -> do
  y <- delay 0 -< x
  z <- delay 100 -< y
  returnA -< (x + y, z)

say :: Kleisli IO String ()
say = Kleisli putStrLn

branch :: Kleisli IO (Int, Maybe Int) String
branch = proc (n, m) -> do
  say -< "n=" ++ show n
  let k = n * 2
      half v = v `div` 2
  if even n
    then say -< "even " ++ show k
    else do
      say -< "odd"
      say -< show (half k)
  r <- case m of
    Nothing -> returnA -< 0
    Just v | v > 10, let w = v - 10 -> do
               say -< "big"
               returnA -< w
           | v < 0 -> returnA -< negate v
    Just v -> returnA -< v + t where t = k
  (a, _) <- Kleisli (\x -> return (x, x)) -< r + n
  n <- returnA -< a + 1000
  say -< "shadowed " ++ show n
  returnA -< show (n, r)

twice :: Kleisli IO Int Int
twice = proc x -> do
  let act = Kleisli (\y -> print (x, y) >> return (x * y))
  z <- act -<< x + 1
  act A.>>> act -<< z


fn :: Int -> Int
fn = proc x -> do { y <- (+ 1) -< x; let { z = y * y }; returnA -< z - x }

nested :: Kleisli IO Int Int
nested = proc x -> do
  y <- (proc q -> do { say -< show q; returnA -< q * 3 }) -< x
  returnA -< y + x

main :: IO ()
main = do
  print (runSF sums [1, 2, 3])
  runKleisli branch (4, Nothing) >>= putStrLn
  runKleisli branch (5, Just 15) >>= putStrLn
  runKleisli branch (5, Just (-3)) >>= putStrLn
  runKleisli branch (5, Just 7) >>= putStrLn
  runKleisli twice 6 >>= print
  print (fn 4)
  runKleisli nested 7 >>= print
