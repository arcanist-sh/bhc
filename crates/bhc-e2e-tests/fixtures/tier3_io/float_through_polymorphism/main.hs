-- A Float passed through polymorphic functions prints as a Float (print
-- (idP 0.25) printed the Double bits of 0.25 as an integer).
import Data.List (sortBy, foldl')
import Data.Ord (comparing)
import qualified Data.Map as M

data P = P { px :: Float, py :: Float } deriving (Show, Eq)

idP :: a -> a
idP x = x

scale :: Num a => a -> [a] -> [a]
scale k = map (* k)

mean :: Fractional a => [a] -> a
mean xs = sum xs / fromIntegral (length xs)

norm :: Floating a => a -> a -> a
norm a b = sqrt (a * a + b * b)

clampTo :: Ord a => a -> a -> a -> a
clampTo lo hi = max lo . min hi

main :: IO ()
main = do
  print (idP (0.25 :: Float), twice (1.25 :: Float))
  print (idP (0.25 :: Float))
  print (twice (1.25 :: Float))
  let fs = [1.5, 0.25, 3.75 :: Float]
  mapM_ print fs
  mapM_ (print . idP) fs
  print (scale 2 fs)
  print (mean fs, norm 3 (4 :: Float))
  print (clampTo 0 1 (1.5 :: Float), clampTo 0 1 (0.5 :: Float))
  print (P 1.5 (idP 2.25))
  print (px (P (idP 0.1) 0))
  print (sortBy (comparing negate) fs)
  print (foldl' (+) 0 fs, foldr max 0 fs)
  print (M.lookup 'a' (M.fromList [('a', 0.5 :: Float)]))
  print (M.findWithDefault 0 'b' (M.fromList [('a', 0.5 :: Float)]))
  print (fmap idP (Just (0.75 :: Float)), either id (const 0) (Left (1.25 :: Float) :: Either Float ()))
  print (zip [1 :: Int ..] fs)
  print (idP (truncate (2.75 :: Float) :: Int), idP (realToFrac (0.1 :: Float) :: Double))
  print (snd (idP ('x', 9.5 :: Float)))
  putStrLn (show (idP (1 / 3 :: Float)) ++ "!")

twice :: Num a => a -> a
twice x = x + x
