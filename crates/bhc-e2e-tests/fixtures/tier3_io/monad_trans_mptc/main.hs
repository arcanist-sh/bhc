-- lift inside an instance of a multi-parameter class (mtl's MonadState)
-- for a user transformer: the transformer is the second instance type.
{-# LANGUAGE FlexibleInstances, MultiParamTypeClasses, UndecidableInstances #-}
import Control.Monad.State (MonadState (..), StateT, evalStateT)
import Control.Monad.Trans.Class (MonadTrans (..))
import Control.Monad.IO.Class (MonadIO (..))

newtype CatchT m a = CatchT { runCatchT :: m (Either String a) }

instance Monad m => Functor (CatchT m) where
  fmap f (CatchT m) = CatchT (m >>= \e -> return (fmap f e))
instance Monad m => Applicative (CatchT m) where
  pure a = CatchT (return (Right a))
  CatchT mf <*> CatchT ma = CatchT (mf >>= \ef -> case ef of
    Left e -> return (Left e)
    Right f -> ma >>= \ea -> return (fmap f ea))
instance Monad m => Monad (CatchT m) where
  CatchT m >>= k = CatchT (m >>= \ea -> case ea of
    Left e -> return (Left e)
    Right a -> runCatchT (k a))
instance MonadTrans CatchT where
  lift m = CatchT (m >>= \a -> return (Right a))
instance MonadIO m => MonadIO (CatchT m) where
  liftIO = lift . liftIO

instance MonadState s m => MonadState s (CatchT m) where
  get = lift get
  put = lift . put

main :: IO ()
main = do
  r <- evalStateT (runCatchT (get >>= \n -> put (n + 1) >> get)) (41 :: Int)
  print (r :: Either String Int)
