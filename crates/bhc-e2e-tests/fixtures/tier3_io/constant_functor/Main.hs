-- transformers' Data.Functor.Constant (bundled library) and GHC.Base's
-- unsafeChr, closure IO model.
import Data.Functor.Constant (Constant (..))
import GHC.Base (unsafeChr)

main :: IO ()
main = do
  print (getConstant (fmap (+ 1) (Constant "kept" :: Constant String Int)))
  print (Constant [1, 2 :: Int] :: Constant [Int] Bool)
  print (getConstant (traverse (\x -> Constant [x * 2]) [1, 2, 3 :: Int]))
  print (getConstant (Constant "ab" <*> (Constant "cd" :: Constant String Int)))
  print (map unsafeChr [104, 105])
