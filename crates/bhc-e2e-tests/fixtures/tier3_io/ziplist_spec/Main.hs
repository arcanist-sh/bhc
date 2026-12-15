-- Control.Applicative's ZipList and GHC.Types' SPEC (bundled companion
-- modules, closure IO model).
{-# LANGUAGE BangPatterns #-}
import Control.Applicative (ZipList (..), liftA2)
import GHC.Types (SPEC (..))

loop :: SPEC -> Int -> Int -> Int
loop !_ acc 0 = acc
loop s acc n = loop s (acc + n) (n - 1)

main :: IO ()
main = do
  print (getZipList (liftA2 (+) (ZipList [1, 2, 3]) (ZipList [10, 20 :: Int])))
  print (getZipList ((,) <$> ZipList "ab" <*> ZipList [True, False]))
  print (getZipList (pure 'x' <* ZipList [(), ()]))
  print (ZipList [1, 2 :: Int])
  print (sum (ZipList [1, 2, 3 :: Int]), ZipList "a" == ZipList "a")
  print (loop SPEC 0 10)
