-- Control.Monad's helpers in Maybe, Either and the list monad, not only IO.
import Control.Monad

main :: IO ()
main = do
  print (filterM (\x -> Just (x > 1)) [1, 2, 3 :: Int])
  print (filterM (\x -> if x > 1 then Right True else Left x) [1, 2 :: Int])
  print (filterM (const [True, False]) [1, 2, 3 :: Int])
  print (foldM (\a x -> [a + x, a * x]) 1 [2, 3 :: Int])
  print (foldM (\a x -> if x > 0 then Just (a + x) else Nothing) 0 [1, -2, 3 :: Int])
  print (zipWithM (\a b -> [a, b]) [1, 2] [3, 4 :: Int])
  print (zipWithM (\a b -> if b > 0 then Just (a + b) else Nothing) [1, 2] [3, 4 :: Int])
  print (replicateM_ 2 [1, 2 :: Int])
  print (replicateM 2 "ab")
  print (zipWithM_ (\a b -> [a, b]) [1, 2] [3, 4 :: Int])
  filterM (\x -> do { print x; return (odd x) }) [1, 2, 3 :: Int] >>= print
  foldM (\a x -> do { print a; return (a + x) }) 0 [1, 2 :: Int] >>= print
  zipWithM_ (\i s -> putStrLn (show i ++ ":" ++ s)) [1 :: Int ..] ["x", "y"]
  replicateM_ 2 (putStrLn "hi")
