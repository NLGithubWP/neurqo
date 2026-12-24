SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND p.CreationDate<='2013-05-17 21:48:57'::timestamp AND p.PostTypeId=5 AND u.Views>=0;
