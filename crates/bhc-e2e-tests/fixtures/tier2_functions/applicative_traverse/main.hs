-- traverse at an Applicative that is no Monad (async's `Concurrently`):
-- explicit, point-free and at a Traversable variable, traverse_, sequenceA;
-- and `pure = Conc . return`, whose `return` is IO's.
module Main where

newtype Conc a = Conc { runConc :: IO a }

instance Functor Conc where
  fmap f (Conc a) = Conc (fmap f a)

instance Applicative Conc where
  pure = Conc . return
  Conc fs <*> Conc as = Conc (fs <*> as)

mapConc :: Traversable t => (a -> IO b) -> t a -> IO (t b)
mapConc f = runConc . traverse (Conc . f)

main :: IO ()
main = do
  rs <- runConc (traverse (\n -> Conc (return (n * n))) [1 .. 5 :: Int])
  print rs
  runConc (pure (5 :: Int)) >>= print
  mapConc (\n -> return (n + 1)) [10, 20, 30 :: Int] >>= print
  runConc (traverse_ (\s -> Conc (putStrLn s)) ["a", "b"])
  runConc (sequenceA [Conc (return 'x'), Conc (return 'y')]) >>= print
  where
    traverse_ f = fmap (const ()) . traverse f
