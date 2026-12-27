module Main where
import A
import Control.Monad.State
main :: IO ()
main = do
  let t = Node (Node Leaf 1 Leaf) (2 :: Int) Leaf
  r <- traverse (\x -> do { print x; pure (x * 2) }) t
  print r
  print (traverse (\x -> if x > 0 then Just (show x) else Nothing) t)
  print (runState (traverse (\x -> do { n <- get; put (n + 1); pure (n, x) }) t) 10)
  print (traverse (\x -> [x, x + 10]) (Rose 1 [Rose 2 []]))
  mapM print (Rose 'a' [Rose 'b' [], Rose 'c' []]) >>= print
  print (traverse Just (Box 'x'))
  print (sequenceA (P 'k' (Just (Right 3 :: Either String Int))))
