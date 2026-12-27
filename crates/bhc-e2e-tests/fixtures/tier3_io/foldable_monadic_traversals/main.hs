module Main where
import Data.Foldable
import Data.IORef
import Control.Monad (foldM)
data Tree a = Leaf | Node (Tree a) a (Tree a) deriving (Show, Foldable)
t1 :: Tree Int
t1 = Node (Node Leaf 1 Leaf) 2 (Node Leaf 5 Leaf)
act :: (Foldable t, Monad m) => (a -> m ()) -> t a -> m ()
act f t = forM_ t f >> mapM_ f t >> traverse_ f t >> for_ t f
app1 :: (Foldable t, Applicative f) => (a -> f b) -> t a -> f ()
app1 f t = traverse_ f t
io1 :: (Foldable t, Show a) => t a -> IO ()
io1 t = do { mapM_ print t; for_ t $ \x -> putStrLn (show x ++ "!"); sequence_ (map print (toList t)) }
sq :: Foldable t => t (IO ()) -> IO ()
sq = sequence_
pf :: (Foldable t, Show a) => t a -> IO ()
pf = mapM_ print
fm :: (Foldable t) => t Int -> IO Int
fm t = foldM (\a b -> do { print (a, b); pure (a + b) }) 0 t
sumR :: Foldable t => t Int -> IO Int
sumR t = do { r <- newIORef 0; for_ t (\x -> modifyIORef r (+ x)); readIORef r }
main :: IO ()
main = do
  act print t1
  act print (Just 'x')
  act print "ab"
  print (app1 (\x -> if x > 0 then Just x else Nothing) t1, app1 (const (Left "no")) t1, app1 (Right :: Int -> Either Int Int) t1)
  io1 t1
  io1 "xy"
  sq (Just (putStrLn "one"))
  sq (Node Leaf (putStrLn "two") Leaf)
  pf t1
  pf (Just True)
  fm t1 >>= print
  fm [1, 2] >>= print
  sumR t1 >>= print
  sumR (3 :: Int, 4) >>= print
