-- Data.Functor.Classes (bundled): Eq1/Ord1/Show1/Read1 and the binary
-- liftings at Maybe, lists, Either, pairs and Identity; showsPrec1 passes
-- showsPrec as a value (spec/BHC-BRIEF-0011).
import Data.Functor.Classes
import Data.Functor.Identity

newtype Wrap f a = Wrap (f a)

instance (Show1 f, Show a) => Show (Wrap f a) where
  showsPrec d (Wrap x) = showsUnaryWith showsPrec1 "Wrap" d x

main :: IO ()
main = do
  print (eq1 (Just 'a') (Just 'a'), eq1 [1, 2] [1, 3 :: Int], compare1 (Just 3) (Just (2 :: Int)))
  print (liftEq (\a b -> a == length b) [1, 2] ["x", "yy"], liftCompare compare [1, 2] [1 :: Int])
  putStrLn (showsPrec1 11 (Just (5 :: Int)) "")
  putStrLn (showsPrec1 0 [Just (1 :: Int)] "")
  putStrLn (showsPrec1 0 (Identity "s") "")
  print (fst (head (readsPrec1 0 "Just 7" :: [(Maybe Int, String)])))
  print (eq2 (Left 1 :: Either Int Char) (Left 1), compare2 (1 :: Int, 'a') (1, 'b'))
  putStrLn (showsPrec2 11 (Right 'q' :: Either Int Char) "")
