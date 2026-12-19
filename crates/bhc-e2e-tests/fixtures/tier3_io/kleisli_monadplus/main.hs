module Main where
import Control.Monad
import Control.Applicative
half :: Int -> Maybe Int
half n = if even n then Just (n `div` 2) else Nothing
safe :: MonadPlus m => (a -> Bool) -> a -> m a
safe p x = mfilter p (return x)
comp :: Monad m => (a -> m a) -> a -> m a
comp f = f >=> f >=> f
main :: IO ()
main = do
  print ((half >=> half) 12, (half <=< half) 6)
  print (mfilter even (Just (3 :: Int)), mfilter even [1 .. 6 :: Int])
  print (safe (> 3) (4 :: Int) :: [Int], safe (> 3) (2 :: Int) :: Maybe Int)
  print (comp (\x -> [x, x + 1]) (0 :: Int))
  (print >=> const (putStrLn "done")) 'x'
  print (Nothing <|> Just 'a', mzero `mplus` [1 :: Int], (mzero :: Maybe ()))
  print (foldr mplus mzero [Nothing, Just 1, Just (2 :: Int)])
  comp (\x -> print x >> return (x * 2)) (3 :: Int) >>= print
